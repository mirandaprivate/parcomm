//! One native Binius64 relation and one Iron Spartan wrapper. Following
//! Binius64's zk_config, all witness-dependent oracles share one masked
//! BaseFold opening. The collection's eight words are public inout values.

use crate::{
    additive_fri::{self, LOG_RATE, MaskedProver, MaskedVerifier},
    outer_merkle::OuterMerkle,
};
use anyhow::{Context, Result, ensure};
use binius_alloc::GlobalAllocator;
use binius_core::{
    ValueVec, Word,
    constraint_system::{ConstraintSystem, InoutSegment},
};
use binius_field::{Ghash128b as F, arch::OptimalPackedB128 as Packed};
use binius_hash::StdHashSuite;
use binius_iop::channel::{
    IOPVerifierChannel,
    oracle_setup::{DummyElem, OracleSetupChannel},
};
use binius_ip::channel::WordIPVerifierChannel;
use binius_prover::{IOPProver, KeyCollection};
use binius_spartan_frontend::{
    compiler::compile,
    constraint_system::{BlindingInfo, WitnessLayout},
};
use binius_spartan_prover::{
    IOPProver as SpartanProver,
    wrapper::{ReplayChannel, ZKWrappedProverChannel},
};
use binius_spartan_verifier::{
    IOPVerifier as SpartanVerifier,
    constraint_system::ConstraintSystemPadded,
    wrapper::{IronSpartanBuilderChannel, ZKWrappedVerifierChannel},
};
use binius_transcript::{ProverTranscript, VerifierTranscript};
use binius_verifier::{IOPVerifier, config::StdChallenger, protocols::shift::WiringEvalClaim};
use std::{sync::Arc, time::Instant};

pub(crate) struct Verifier {
    inner: IOPVerifier,
    outer: SpartanVerifier<F>,
    layout: Arc<WitnessLayout<F>>,
    pcs: MaskedVerifier,
}

impl Verifier {
    pub fn new(cs: ConstraintSystem) -> Result<Self> {
        let start = Instant::now();
        cs.validate()?;
        ensure!(cs.n_inout == 8, "expected eight public collection words");
        ensure!(cs.n_private != 0, "empty private trace");
        let public_log = cs.log_public_words(InoutSegment::Public);
        let inner = IOPVerifier::new(cs, public_log);
        let dummy = [Word::ZERO; 8];

        // The wiring claim is evaluated over public data by verify_collection.
        // It contributes no arithmetic to the symbolic circuit or its replay.
        let mut builder = IronSpartanBuilderChannel::<F>::new();
        let _ = inner.verify(&dummy, &mut builder)?;
        let (system, layout) = compile(builder.finish());
        let padded = ConstraintSystemPadded::new(system, BlindingInfo::default());
        let layout = Arc::new(layout.with_blinding(*padded.blinding_info()));
        let outer = SpartanVerifier::new(padded);

        // Replay the joint order to derive the round boundaries, including
        // the integer multiplication lookup when the circuit needs it.
        let mut setup = OracleSetupChannel::new(true);
        let outer_cs = outer.constraint_system();
        IOPVerifierChannel::<F>::recv_oracle(&mut setup, outer_cs.precommit_len(), true)?;
        let _ = inner.verify(&dummy, &mut setup)?;
        let public = vec![DummyElem::<F>::default(); 1 << outer_cs.log_public()];
        outer.verify((), &public, &mut setup)?;
        let schedule = setup.into_oracle_schedule();
        let n_specs = schedule.specs().len();
        ensure!(
            n_specs == 4 + usize::from(inner.constraint_system().n_imul_constraints() != 0)
                && schedule.specs()[1].len == inner.n_witness_elems(),
            "expected precommit, native trace, optional lookup, private and mask oracles"
        );
        // Enforces ZK flags, independent masks, fresh query pads and rate.
        let pcs = additive_fri::compile(schedule)?;
        eprintln!("outer_mul={}", outer_cs.mul_constraints().len());
        eprintln!("native_oracles={n_specs}");
        eprintln!("native_rounds={}", pcs.layouts().len());
        eprintln!(
            "native_verifier_setup_s={:.9}",
            start.elapsed().as_secs_f64()
        );
        Ok(Self {
            inner,
            outer,
            layout,
            pcs,
        })
    }

    pub fn verify_collection(&self, words: &[Word; 8], proof: Vec<u8>) -> Result<()> {
        let start = Instant::now();
        let mut transcript = VerifierTranscript::new(StdChallenger::default(), proof);
        let channel = self
            .pcs
            .create_channel_from_transcript::<StdHashSuite, StdChallenger, _>(&mut transcript);
        let mut wrapped =
            ZKWrappedVerifierChannel::new(channel, &self.outer, Arc::clone(&self.layout))?;
        let inout = wrapped.observe_words(words);
        let claim = self.inner.verify(&inout, &mut wrapped)?;
        let read = |elem| {
            wrapped
                .public_value(elem)
                .context("nonpublic wiring evaluation")
        };
        WiringEvalClaim {
            eval_fn: claim.eval_fn,
            inputs: claim.inputs.iter().map(read).collect::<Result<Vec<_>>>()?,
            claimed: read(&claim.claimed)?,
        }
        .check_native()?;
        wrapped.finish()?;
        transcript.finalize()?;
        eprintln!("native_verify_s={:.9}", start.elapsed().as_secs_f64());
        Ok(())
    }
}

pub(crate) struct Prover {
    keys: KeyCollection,
    outer: SpartanProver<F>,
    layout: Arc<WitnessLayout<F>>,
    pcs: MaskedProver,
}

impl Prover {
    pub fn new(v: &Verifier) -> Result<Self> {
        let start = Instant::now();
        // Match the existing wrapper's memory limit. This is a lower bound
        // for retained masked messages and codewords, excluding tree nodes.
        let elements: u128 = v.pcs.layouts().iter().map(|l| 1u128 << l.log_len).sum();
        let bytes = elements * (2 + (2 << LOG_RATE)) * size_of::<F>() as u128;
        eprintln!("retained_basefold_bytes={bytes}");
        if let Some(limit) = std::env::var_os("PARCOMM_OUTER_MEMORY_BYTES") {
            let limit = limit
                .to_str()
                .context("invalid outer memory limit")?
                .parse::<u128>()?;
            ensure!(
                bytes <= limit,
                "retained BaseFold data exceeds {limit} bytes"
            );
        }
        let keys = KeyCollection::build(v.inner.constraint_system(), InoutSegment::Public);
        let outer = SpartanProver::new(v.outer.constraint_system().clone());
        let pcs = additive_fri::prover(&v.pcs);
        eprintln!("native_prover_setup_s={:.9}", start.elapsed().as_secs_f64());
        Ok(Self {
            keys,
            outer,
            layout: Arc::clone(&v.layout),
            pcs,
        })
    }

    pub fn prove(&self, v: &Verifier, witness: &ValueVec) -> Result<Vec<u8>> {
        let start = Instant::now();
        ensure!(
            Arc::ptr_eq(&self.layout, &v.layout),
            "mismatched verifier setup"
        );
        let cs = v.inner.constraint_system();
        let words = witness.inout();
        ensure!(
            words.len() == cs.n_inout
                && witness.non_public().len() == cs.n_private
                && witness.public().len() == cs.n_public_values()
                && witness.public().starts_with(&cs.constants),
            "witness layout or constants disagree with the native circuit"
        );
        let alloc = GlobalAllocator;
        let mut rng = rand::rng();
        let mut transcript = ProverTranscript::new(StdChallenger::default());
        let merkle = OuterMerkle::new(&mut transcript, true);
        let channel = self.pcs.create_channel(merkle, &mut rng, alloc);
        let mut wrapped = ZKWrappedProverChannel::new(
            channel,
            &self.outer,
            Arc::clone(&self.layout),
            &alloc,
            &mut rng,
            |replay: &mut ReplayChannel<F>| {
                let inout = replay.observe_words(words);
                let _ = v
                    .inner
                    .verify(&inout, replay)
                    .expect("fixed native IOP replay");
            },
        );
        // IOPProver observes witness.inout() exactly once before committing
        // the hidden segment. Only the verifier and replay observe it above.
        IOPProver::prove_borrowed::<_, Packed, _>(
            &v.inner,
            &self.keys,
            witness,
            &mut wrapped,
            &alloc,
        )?;
        eprintln!("native_iop_s={:.9}", start.elapsed().as_secs_f64());
        let start = Instant::now();
        wrapped.finish(rng)?;
        let proof = transcript.finalize();
        eprintln!(
            "spartan_and_joint_pcs_s={:.9}",
            start.elapsed().as_secs_f64()
        );
        Ok(proof)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use binius_frontend::{CircuitBuilder, Wire};
    use binius_verifier::zk_config::ZKVerifier;

    fn fixture(with_imul: bool) -> Result<(ConstraintSystem, ValueVec)> {
        let builder = CircuitBuilder::new();
        let private: [Wire; 16] = std::array::from_fn(|_| builder.add_witness());
        let public: [Wire; 8] = std::array::from_fn(|_| builder.add_inout());
        for (pair, output) in private.chunks_exact(2).zip(public) {
            let and = builder.band(pair[0], pair[1]);
            let result = if with_imul {
                let (hi, lo) = builder.imul(pair[0], pair[1]);
                builder.bxor(and, builder.bxor(hi, lo))
            } else {
                and
            };
            builder.assert_eq("output", result, output);
        }
        let circuit = builder.build();
        let mut values = circuit.new_witness_filler();
        for (i, output) in public.into_iter().enumerate() {
            let x = 0x9e37_79b9_7f4a_7c15u64.wrapping_mul(i as u64 + 1);
            let y = 0xdead_beef_1234_5678u64.rotate_right(i as u32);
            let product = if with_imul { x as u128 * y as u128 } else { 0 };
            values[private[2 * i]] = Word(x);
            values[private[2 * i + 1]] = Word(y);
            values[output] = Word((x & y) ^ product as u64 ^ (product >> 64) as u64);
        }
        circuit.populate_wire_witness(&mut values)?;
        let witness = values.into_value_vec();
        let cs = circuit.constraint_system().clone();
        cs.verify(&witness)?;
        Ok((cs, witness))
    }

    #[test]
    fn native_single_matches_standard_zk_verifier() -> Result<()> {
        for with_imul in [false, true] {
            let (cs, witness) = fixture(with_imul)?;
            let standard = ZKVerifier::<StdHashSuite>::setup(cs.clone(), LOG_RATE)?;
            let verifier = Verifier::new(cs)?;
            let prover = Prover::new(&verifier)?;
            let proof = prover.prove(&verifier, &witness)?;
            let words: [Word; 8] = witness.inout().try_into()?;
            verifier.verify_collection(&words, proof.clone())?;
            let mut transcript = VerifierTranscript::new(StdChallenger::default(), proof);
            standard.verify(&words, &mut transcript)?;
            transcript.finalize()?;
        }
        Ok(())
    }

    #[test]
    fn native_single_binds_public_words_and_rejects_tampering() -> Result<()> {
        let (cs, witness) = fixture(true)?;
        let words: [Word; 8] = witness.inout().try_into()?;
        let verifier = Verifier::new(cs)?;
        let prover = Prover::new(&verifier)?;
        let proof = prover.prove(&verifier, &witness)?;
        let fresh = prover.prove(&verifier, &witness)?;
        assert_ne!(&proof[..32], &fresh[..32]);
        verifier.verify_collection(&words, fresh)?;
        for i in 0..words.len() {
            let mut wrong = words;
            wrong[i].0 ^= 1;
            assert!(verifier.verify_collection(&wrong, proof.clone()).is_err());
        }
        let mut changed = proof.clone();
        *changed.last_mut().unwrap() ^= 1;
        assert!(verifier.verify_collection(&words, changed).is_err());
        let mut trailing = proof.clone();
        trailing.push(0);
        assert!(verifier.verify_collection(&words, trailing).is_err());
        assert!(
            verifier
                .verify_collection(&words, proof[..proof.len() - 1].to_vec())
                .is_err()
        );
        Ok(())
    }
}
