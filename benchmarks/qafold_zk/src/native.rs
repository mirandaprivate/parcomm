//! One native Binius64 relation and one Iron Spartan wrapper. Following
//! Binius64's zk_config, all witness-dependent oracles share one masked
//! BaseFold opening. The collection's eight words are public inout values.

use crate::additive_fri::{OuterChallenger, OuterHashSuite};
#[cfg(feature = "preprocessed-wiring")]
use crate::wiring_proof::{IndexBudget, MatrixKey, TARGET_BLOCK_LOG, WiringKey};
use crate::{
    additive_fri::{self, LOG_RATE, MaskedProver, MaskedVerifier},
    outer_merkle::OuterMerkle,
};
use anyhow::{Context, Result, ensure};
use binius_alloc::GlobalAllocator;
#[cfg(test)]
use binius_core::ConstraintSystem;
use binius_core::constraint_system::implicit::Implicit;
use binius_core::{ValueVec, Word, constraint_system::InoutSegment};
use binius_field::{Ghash128b as F, arch::OptimalPackedB128 as Packed};
use binius_iop::channel::{IOPVerifierChannel, oracle_setup::OracleSetupChannel};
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
use binius_spartan_verifier::wrapper::zk_wrapped_channel::MatrixClaim;
use binius_spartan_verifier::{
    IOPVerifier as SpartanVerifier,
    constraint_system::ConstraintSystemPadded,
    wrapper::{IronSpartanBuilderChannel, ZKWrappedVerifierChannel},
};
use binius_transcript::{ProverTranscript, VerifierTranscript};
use binius_verifier::{IOPVerifier, protocols::shift::WiringEvalClaim};
use std::{sync::Arc, time::Instant};

// Only the prover replay may evaluate Section 6 matrices directly.
enum MatrixMode {
    Direct,
    #[cfg(feature = "preprocessed-wiring")]
    Replay,
    #[cfg(feature = "preprocessed-wiring")]
    Authenticated([F; 3]),
}

pub(crate) struct Verifier {
    inner: IOPVerifier,
    outer: SpartanVerifier<F>,
    layout: Arc<WitnessLayout<F>>,
    pcs: MaskedVerifier,
    #[cfg(feature = "preprocessed-wiring")]
    wiring: Option<(WiringKey, MatrixKey)>,
}

impl Verifier {
    #[cfg(test)]
    pub fn new(cs: ConstraintSystem) -> Result<Self> {
        let start = Instant::now();
        cs.validate()?;
        ensure!(cs.n_inout == 8, "expected eight public collection words");
        ensure!(cs.n_private != 0, "empty private trace");
        let public_log = cs.log_public_words(InoutSegment::Public);
        let inner = IOPVerifier::new(cs, public_log);
        Self::setup(inner, start, IronSpartanBuilderChannel::new())
    }

    pub fn from_templates(cs: Implicit) -> Result<Self> {
        Self::build_templates(cs, IronSpartanBuilderChannel::new())
    }

    #[cfg(feature = "preprocessed-wiring")]
    pub(crate) fn compact_templates(cs: Implicit) -> Result<Self> {
        Self::build_templates(cs, IronSpartanBuilderChannel::with_compact_public())
    }

    fn build_templates(cs: Implicit, builder: IronSpartanBuilderChannel<F>) -> Result<Self> {
        let start = Instant::now();
        ensure!(
            cs.header.n_inout == 8 && cs.header.n_private > 0,
            "invalid implicit public interface"
        );
        let inner = IOPVerifier::new_implicit(Arc::new(cs)).map_err(anyhow::Error::msg)?;
        Self::setup(inner, start, builder)
    }
    #[cfg(feature = "preprocessed-wiring")]
    pub fn from_section6(cs: Implicit) -> Result<Self> {
        Self::setup_section6(cs, IndexBudget::prover()?)
    }

    #[cfg(feature = "preprocessed-wiring")]
    pub fn from_section6_online(cs: Implicit) -> Result<Self> {
        Self::setup_section6(cs, IndexBudget::default())?.into_online()
    }

    #[cfg(feature = "preprocessed-wiring")]
    fn setup_section6(cs: Implicit, mut budget: IndexBudget) -> Result<Self> {
        let mut verifier = Self::compact_templates(cs)?;
        let start = Instant::now();
        verifier.wiring = Some((
            WiringKey::setup_with_budget(&verifier.inner, TARGET_BLOCK_LOG, &mut budget)?,
            MatrixKey::setup(
                verifier.outer.constraint_system(),
                verifier.layout.public_prefix_len(),
                &mut budget,
            )?,
        ));
        let l = &verifier.layout;
        eprintln!(
            "native_literals={} spartan_public_live={} constants={} inout={} derived={} public_padded={}",
            verifier.inner.constraint_system().constants.len(),
            l.public_prefix_len(),
            l.n_constants(),
            l.n_inout(),
            l.n_derived(),
            l.public_size()
        );
        budget.report();
        eprintln!("wiring_setup_s={:.9}", start.elapsed().as_secs_f64());
        Ok(verifier)
    }

    /// Only the prover needs the templates and the indexed Spartan rows.
    #[cfg(feature = "preprocessed-wiring")]
    pub fn into_online(mut self) -> Result<Self> {
        let (key, matrix) = self
            .wiring
            .as_mut()
            .context("missing Section 6 computation commitment")?;
        key.release_plan();
        matrix.release_cache();
        self.inner.release_implicit_wiring();
        self.outer.release_wiring();
        Ok(self)
    }

    fn setup(
        inner: IOPVerifier,
        start: Instant,
        mut builder: IronSpartanBuilderChannel<F>,
    ) -> Result<Self> {
        let dummy = [Word::ZERO; 8];

        // Section 6 settles the wiring claim with a separate evaluation proof.
        // It contributes no arithmetic to the symbolic circuit or its replay.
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
        outer.record_oracles(&mut setup)?;
        let schedule = setup.into_oracle_schedule();
        let n_specs = schedule.specs().len();
        ensure!(
            n_specs
                == 4 + usize::from(
                    inner.implicit().map_or_else(
                        || inner.constraint_system().n_imul_constraints(),
                        |x| x.counts[2]
                    ) != 0
                )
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
            #[cfg(feature = "preprocessed-wiring")]
            wiring: None,
        })
    }

    #[cfg(test)]
    pub(crate) fn public_sizes(&self) -> (usize, usize, usize, usize) {
        let l = &self.layout;
        (l.n_constants(), l.n_inout(), l.n_derived(), l.public_size())
    }

    #[cfg(all(test, feature = "preprocessed-wiring"))]
    pub(crate) fn rebuild_public_arguments(
        &self,
        words: &[Word; 8],
        joint: Vec<u8>,
    ) -> Result<Vec<u8>> {
        use crate::wiring_proof::join;
        let (key, matrix) = self.wiring.as_ref().context("missing index keys")?;
        let now = Instant::now();
        let (claim, outer) = self.verify_joint(words, joint.clone(), MatrixMode::Replay)?;
        let replay = now.elapsed();
        let spartan = matrix.prove(
            self.outer.constraint_system(),
            words,
            &outer.context("missing matrix claim")?,
        )?;
        let matrix_time = now.elapsed() - replay;
        let shift = key.prove(&self.inner, words, &claim.defer())?;
        eprintln!(
            "replay_reference_s={:.9} matrix_prove_s={:.9} shift_prove_s={:.9} matrix_bytes={} shift_bytes={}",
            replay.as_secs_f64(),
            matrix_time.as_secs_f64(),
            (now.elapsed() - replay - matrix_time).as_secs_f64(),
            spartan.len(),
            shift.len()
        );
        join(joint, join(shift, spartan)?)
    }

    // All Section 6 entry points use this method, including the prover self-check.
    // Missing keys or an old joint-only frame must never select direct evaluation.
    #[cfg(feature = "preprocessed-wiring")]
    pub fn verify_section6(&self, words: &[Word; 8], proof: Vec<u8>) -> Result<()> {
        let (key, matrix) = self
            .wiring
            .as_ref()
            .context("missing Section 6 computation commitment")?;
        let start = Instant::now();
        let (joint, extra) = crate::wiring_proof::split(proof)?;
        let (sparse, mut spartan) = crate::wiring_proof::split(extra)?;
        let values = MatrixKey::read_values(&mut spartan)?;
        let (claim, outer) = self.verify_joint(words, joint, MatrixMode::Authenticated(values))?;
        let joint_time = start.elapsed();
        key.verify(words, &claim.defer(), sparse)?;
        let shift_time = start.elapsed() - joint_time;
        matrix.verify(
            words,
            outer.context("missing Spartan matrix query")?,
            spartan,
        )?;
        let total = start.elapsed();
        if std::env::var_os("PARCOMM_VERIFY_PROFILE").is_some() {
            eprintln!(
                "joint_verify_s={:.9} shift_proof_verify_s={:.9} matrix_proof_verify_s={:.9}",
                joint_time.as_secs_f64(),
                shift_time.as_secs_f64(),
                (total - joint_time - shift_time).as_secs_f64()
            );
        }
        eprintln!("wiring_verify_s={:.9}", (total - joint_time).as_secs_f64());
        eprintln!("native_verify_s={:.9}", total.as_secs_f64());
        Ok(())
    }

    // Direct evaluation is only for non-Section-6 collection fixtures.
    pub fn verify_collection(&self, words: &[Word; 8], proof: Vec<u8>) -> Result<()> {
        #[cfg(feature = "preprocessed-wiring")]
        ensure!(self.wiring.is_none(), "Section 6 requires matrix proofs");
        let start = Instant::now();
        let (claim, outer) = self.verify_joint(words, proof, MatrixMode::Direct)?;
        ensure!(outer.is_none(), "unexpected deferred Spartan claim");
        let joint = start.elapsed();
        claim.check_native()?;
        if std::env::var_os("PARCOMM_VERIFY_PROFILE").is_some() {
            eprintln!(
                "joint_verify_s={:.9} shift_wiring_s={:.9}",
                joint.as_secs_f64(),
                (start.elapsed() - joint).as_secs_f64()
            );
        }
        eprintln!("native_verify_s={:.9}", start.elapsed().as_secs_f64());
        Ok(())
    }

    // The returned public claim must be discharged against this setup.
    fn verify_joint(
        &self,
        words: &[Word; 8],
        proof: Vec<u8>,
        mode: MatrixMode,
    ) -> Result<(WiringEvalClaim<'_, F>, Option<MatrixClaim<F>>)> {
        let mut transcript = VerifierTranscript::new(OuterChallenger::default(), proof);
        let channel = self
            .pcs
            .create_channel_from_transcript::<OuterHashSuite, OuterChallenger, _>(&mut transcript);
        let mut wrapped =
            ZKWrappedVerifierChannel::new(channel, &self.outer, Arc::clone(&self.layout))?;
        let start_inner = Instant::now();
        let inout = wrapped.observe_words(words);
        let claim = self.inner.verify(&inout, &mut wrapped)?;
        let read = |elem| {
            wrapped
                .public_value(elem)
                .context("nonpublic wiring evaluation")
        };
        let public = WiringEvalClaim {
            eval_fn: claim.eval_fn,
            inputs: claim.inputs.iter().map(read).collect::<Result<Vec<_>>>()?,
            claimed: read(&claim.claimed)?,
        };
        let took_inner = start_inner.elapsed();
        let outer = match mode {
            #[cfg(feature = "preprocessed-wiring")]
            MatrixMode::Authenticated(values) => Some(wrapped.finish_deferred(values)?),
            #[cfg(feature = "preprocessed-wiring")]
            MatrixMode::Replay => Some(wrapped.finish_for_prover()?),
            MatrixMode::Direct => {
                wrapped.finish()?;
                None
            }
        };
        transcript.finalize()?;
        if std::env::var_os("PARCOMM_VERIFY_PROFILE").is_some() {
            eprintln!(
                "public_replay_s={:.9} joint_finish_s={:.9}",
                took_inner.as_secs_f64(),
                (start_inner.elapsed() - took_inner).as_secs_f64()
            );
        }
        Ok((public, outer))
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
        ensure!(
            v.outer.has_wiring(),
            "cannot prove with an online verifier key"
        );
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
        let keys = match v.inner.implicit() {
            Some(system) => KeyCollection::build_shared(system),
            None => KeyCollection::build(v.inner.constraint_system(), InoutSegment::Public),
        };
        let (key_bytes, logical_refs) = keys.shift_stats();
        eprintln!("native_shift_key_bytes={key_bytes}");
        eprintln!("native_shift_logical_refs={logical_refs}");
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
        let mut transcript = ProverTranscript::new(OuterChallenger::default());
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
        if v.inner.implicit().is_some() {
            IOPProver::prove_implicit::<_, Packed, _>(
                &v.inner,
                &self.keys,
                witness,
                &mut wrapped,
                &alloc,
            )?;
        } else {
            IOPProver::prove_borrowed::<_, Packed, _>(
                &v.inner,
                &self.keys,
                witness,
                &mut wrapped,
                &alloc,
            )?;
        }
        eprintln!("native_iop_s={:.9}", start.elapsed().as_secs_f64());
        let start = Instant::now();
        wrapped.finish(rng)?;
        let proof = transcript.finalize();
        eprintln!(
            "spartan_and_joint_pcs_s={:.9}",
            start.elapsed().as_secs_f64()
        );
        #[cfg(feature = "preprocessed-wiring")]
        if let Some((key, matrix)) = &v.wiring {
            let start = Instant::now();
            let words: &[Word; 8] = words.try_into()?;
            // Replay only public transcript data. No witness wire can become
            // an unmasked lookup value, even if the wrapped circuit changes.
            let (claim, outer) = v.verify_joint(words, proof.clone(), MatrixMode::Replay)?;
            let sparse = key.prove(&v.inner, words, &claim.defer())?;
            let spartan = matrix.prove(
                v.outer.constraint_system(),
                words,
                &outer.context("missing Spartan matrix query")?,
            )?;
            eprintln!(
                "shift_proof_bytes={} matrix_proof_bytes={}",
                sparse.len(),
                spartan.len()
            );
            let sparse = crate::wiring_proof::join(sparse, spartan)?;
            eprintln!(
                "wiring_prove_s={:.9} wiring_proof_bytes={}",
                start.elapsed().as_secs_f64(),
                sparse.len() + 8
            );
            return crate::wiring_proof::join(proof, sparse);
        }
        Ok(proof)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use binius_frontend::{CircuitBuilder, Wire};
    use binius_verifier::zk_config::ZKVerifier;

    #[test]
    fn compact_transpose_only_derives_public_values() {
        use binius_field::{BinaryField1b, ExtensionField};
        use binius_spartan_frontend::{
            circuit_builder::{
                CircuitBuilder as _, ConstraintBuilder, InstanceGenerator, WitnessGenerator,
            },
            constraint_system::ConstraintWire,
        };
        use binius_spartan_verifier::wrapper::gadgets::square_transpose;

        let mut builder = ConstraintBuilder::<F>::new().with_compact_public();
        let wires = (0..128).map(|_| builder.alloc_inout()).collect::<Vec<_>>();
        let outputs = square_transpose::<_, BinaryField1b>(&mut builder, &wires);
        // Use all outputs in surviving constraints.
        for output in outputs {
            builder.assert_zero(output);
        }
        let (_, layout) = builder.build().finalize();
        assert_eq!(layout.n_derived(), 128);
        let mut instance = InstanceGenerator::for_wrapper(&layout);
        let mut witness = WitnessGenerator::new(&layout);
        let mut native = (0..128)
            .map(|i| F::new(0x2c85_f771u128.wrapping_pow(i + 3)))
            .collect::<Vec<_>>();
        let inputs = wires
            .iter()
            .zip(&native)
            .map(|(&w, &x)| instance.write_inout(w, x))
            .collect::<Vec<_>>();
        let known = wires
            .iter()
            .zip(&native)
            .map(|(&w, &x)| witness.write_inout(w, x))
            .collect::<Vec<_>>();
        <F as ExtensionField<BinaryField1b>>::square_transpose(&mut native);
        let result = square_transpose::<_, BinaryField1b>(&mut instance, &inputs);
        let replay = square_transpose::<_, BinaryField1b>(&mut witness, &known);
        assert!(
            result
                .iter()
                .zip(&native)
                .all(|(x, y)| x.value() == Some(*y))
        );
        assert!(replay.iter().zip(&native).all(|(x, y)| x.val() == *y));
        let dense = witness.build().unwrap();
        assert_eq!(
            instance.public(),
            &dense.public()[..layout.public_prefix_len()]
        );
        assert!(instance.public().len() < layout.public_size());

        // A single masked input must prevent the public-only optimization.
        let mut mixed = ConstraintBuilder::<F>::new().with_compact_public();
        let mut inputs = vec![mixed.alloc_inout(); 128];
        inputs[127] = mixed.alloc_precommit();
        assert!(!mixed.can_derive_publicly(inputs[127]));
        let _ = square_transpose::<_, BinaryField1b>(&mut mixed, &inputs);
        let (cs, _) = mixed.build().finalize();
        assert!(!cs.mul_constraints().is_empty());
        assert!(cs.n_private() > 0);
        let missing = instance.placeholder_precommit(ConstraintWire::precommit(0));
        assert!(!instance.can_derive_publicly(missing));
    }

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

    #[cfg(feature = "preprocessed-wiring")]
    fn families(cs: ConstraintSystem, copies: usize) -> Implicit {
        use binius_core::{ValueIndex, constraint_system::implicit::Family};
        let mut header = cs.clone();
        header.zero_constraints.clear();
        header.and_constraints.clear();
        header.imul_constraints.clear();
        header.bmul_constraints.clear();
        header.n_private *= copies;
        let constants = (0..cs.constants.len() as u32)
            .map(ValueIndex::constant)
            .collect();
        let ports = (0..cs.n_inout as u32)
            .map(ValueIndex::inout)
            .cycle()
            .take(cs.n_inout * copies)
            .collect::<Vec<_>>();
        let family = Family::new(Arc::new(cs), copies, constants, ports.into(), 0);
        Implicit::new(header, vec![family])
    }

    #[cfg(feature = "preprocessed-wiring")]
    #[test]
    fn preprocessed_wiring_matches_public_matrix() -> Result<()> {
        use binius_field::{Field, util::FieldFn};
        use binius_verifier::protocols::shift::DeferredWiringClaim;
        let words = [Word(5); 8];
        for copies in [1, 19, 257] {
            let (cs, _) = fixture(copies != 1)?;
            let inner = IOPVerifier::new_implicit(Arc::new(families(cs, copies)))
                .map_err(anyhow::Error::msg)?;
            let mut key = WiringKey::setup(&inner)?;
            let inputs = (0..=inner.wiring().hidden_segment().log_len())
                .map(|i| F::new(0xdecaf * (i + 1) as u128))
                .collect::<Vec<_>>();
            let claimed = inner.wiring().call_native(&inputs);
            let claim = DeferredWiringClaim { inputs, claimed };
            let bytes = key.prove(&inner, &words, &claim)?;
            // Online verification must still work after discarding every
            // cached address, even if a second proof is no longer possible.
            key.release_plan();
            assert!(key.prove(&inner, &words, &claim).is_err());
            let start = Instant::now();
            key.verify(&words, &claim, bytes.clone())?;
            eprintln!(
                "shift_copies={copies} shift_verify_s={:.9} shift_bytes={}",
                start.elapsed().as_secs_f64(),
                bytes.len()
            );
            // Same widths and same number of terms, but a different public
            // matrix row order. Comparing lengths alone must never suffice.
            let (mut other, _) = fixture(copies != 1)?;
            other.zero_constraints.reverse();
            other.and_constraints.reverse();
            let other = IOPVerifier::new_implicit(Arc::new(families(other, copies)))
                .map_err(anyhow::Error::msg)?;
            let other_key = WiringKey::setup(&other)?;
            assert!(other_key.verify(&words, &claim, bytes.clone()).is_err());
            let mut wrong = claim.clone();
            wrong.claimed += F::ONE;
            assert!(key.verify(&words, &wrong, bytes.clone()).is_err());
            wrong = claim.clone();
            wrong.inputs[1] += F::ONE;
            assert!(key.verify(&words, &wrong, bytes.clone()).is_err());
            assert!(key.verify(&[Word(6); 8], &claim, bytes.clone()).is_err());
            for at in [0, 32, bytes.len() / 2, bytes.len() - 1] {
                let mut bad = bytes.clone();
                bad[at] ^= 1;
                assert!(key.verify(&words, &claim, bad).is_err());
            }
            let mut bad = bytes.clone();
            bad.push(1);
            assert!(key.verify(&words, &claim, bad).is_err());
            assert!(
                key.verify(&words, &claim, bytes[..bytes.len() - 1].to_vec())
                    .is_err()
            );
        }
        Ok(())
    }

    #[cfg(feature = "preprocessed-wiring")]
    #[test]
    fn preprocessed_wiring_carries_and_aliased_ports() -> Result<()> {
        use crate::wiring_proof::{join, split};
        use binius_core::{ValueIndex, constraint_system::implicit::Family};
        use binius_field::{Field, util::FieldFn};
        use binius_verifier::protocols::shift::DeferredWiringClaim;

        let b = CircuitBuilder::new();
        let input = b.add_witness();
        let left = b.add_inout();
        let right = b.add_inout();
        let c = b.add_constant(Word(0x12345));
        let masked = b.band(b.rotr(b.shl(input, 3), 5), b.bxor(left, c));
        b.assert_eq("port", b.bxor(masked, b.shl(input, 7)), right);
        let template = Arc::new(b.build().constraint_system().clone());
        let mut header = (*template).clone();
        header.zero_constraints.clear();
        header.and_constraints.clear();
        header.imul_constraints.clear();
        header.bmul_constraints.clear();
        let mut families = vec![];
        // Starts need not be aligned. At instance zero both ports alias,
        // then may refer to distinct public and private words.
        let mut offset = 127;
        for copies in [3, 1025, 1, 513] {
            let constants = (0..template.constants.len() as u32)
                .map(ValueIndex::constant)
                .collect();
            let ports = (0..copies)
                .flat_map(|i| {
                    let public = ValueIndex::inout((i % 2) as u32);
                    let other = match i % 3 {
                        0 => public,
                        1 => ValueIndex::private((i % 127) as u32),
                        _ => ValueIndex::inout((1 - i % 2) as u32),
                    };
                    [public, other]
                })
                .collect::<Vec<_>>();
            families.push(Family::new(
                template.clone(),
                copies,
                constants,
                ports.into(),
                offset,
            ));
            offset += copies * template.n_private;
        }
        header.n_private = offset;
        let inner = IOPVerifier::new_implicit(Arc::new(Implicit::new(header, families)))
            .map_err(anyhow::Error::msg)?;
        let key = WiringKey::setup(&inner)?;
        let words = [Word(9); 8];
        for boolean in [true, false] {
            let inputs: Vec<F> = (0..=inner.wiring().hidden_segment().log_len())
                .map(|i| {
                    if boolean {
                        if i % 3 == 0 { F::ONE } else { F::ZERO }
                    } else {
                        F::new(0x702a798bacd1_u128.wrapping_pow(i as u32 + 2))
                    }
                })
                .collect();
            let claimed = inner.wiring().call_native(&inputs);
            let claim = DeferredWiringClaim { inputs, claimed };
            let bytes = key.prove(&inner, &words, &claim)?;
            key.verify(&words, &claim, bytes.clone())?;
            let (prefix, ports) = split(bytes)?;
            let (flat, local) = split(prefix.clone())?;
            let (sum, factors) = split(ports.clone())?;
            let (t, h) = split(factors)?;
            let swapped = join(sum, join(h, t)?)?;
            assert!(key.verify(&words, &claim, join(prefix, swapped)?).is_err());
            assert!(
                key.verify(&words, &claim, join(join(flat, ports)?, local)?)
                    .is_err()
            );
        }
        Ok(())
    }

    #[cfg(feature = "preprocessed-wiring")]
    #[test]
    fn preprocessed_wiring_port_tiles() -> Result<()> {
        use crate::wiring_proof::{join, split};
        use binius_core::{ValueIndex, constraint_system::implicit::Family};
        use binius_field::util::FieldFn;
        use binius_verifier::protocols::shift::DeferredWiringClaim;

        // Cross both a slot boundary and a word boundary. Some ports
        // alias, some switch segments, and the final block is incomplete.
        let b = CircuitBuilder::new();
        let input = b.add_witness();
        for _ in 0..143 {
            let port = b.add_inout();
            b.assert_eq("port", input, port);
        }
        let template = Arc::new(b.build().constraint_system().clone());
        let mut header = (*template).clone();
        header.zero_constraints.clear();
        let copies = 259;
        let offset = 192;
        header.n_private = offset + copies * template.n_private;
        let constants = (0..template.constants.len() as u32)
            .map(ValueIndex::constant)
            .collect();
        let ports = (0..copies)
            .flat_map(|i| {
                (0..143).map(move |slot| match (slot + i) % 8 {
                    0 => ValueIndex::inout(0),
                    1 => ValueIndex::private(63),
                    _ => ValueIndex::private(((slot + i % 4) % 144) as u32),
                })
            })
            .collect::<Vec<_>>();
        let family = Family::new(template, copies, constants, ports.into(), offset);
        let inner = IOPVerifier::new_implicit(Arc::new(Implicit::new(header, vec![family])))
            .map_err(anyhow::Error::msg)?;
        let mut key = WiringKey::setup(&inner)?;
        let words = [Word(19); 8];
        let inputs: Vec<_> = (0..=inner.wiring().hidden_segment().log_len())
            .map(|i| F::new(0xabe7_0021_u128.wrapping_pow(i as u32 + 3)))
            .collect();
        let claimed = inner.wiring().call_native(&inputs);
        let claim = DeferredWiringClaim { inputs, claimed };
        let bytes = key.prove(&inner, &words, &claim)?;
        key.release_plan();
        drop(inner);
        key.verify(&words, &claim, bytes.clone())?;
        let (prefix, ports) = split(bytes)?;
        let (sum, factors) = split(ports)?;
        let (template, routes) = split(factors)?;
        let (mut product, leaves) = split(routes)?;
        let (pattern, positions) = split(leaves.clone())?;
        let frame = |proof| {
            join(
                prefix.clone(),
                join(sum.clone(), join(template.clone(), proof)?)?,
            )
        };
        let swapped = join(product.clone(), join(positions, pattern)?)?;
        assert!(key.verify(&words, &claim, frame(swapped)?).is_err());
        product[0] ^= 1;
        assert!(
            key.verify(&words, &claim, frame(join(product, leaves)?)?)
                .is_err()
        );
        Ok(())
    }

    #[cfg(feature = "preprocessed-wiring")]
    #[test]
    fn preprocessed_wiring_control_pattern_reuse() -> Result<()> {
        use binius_field::{Field, util::FieldFn};
        use binius_verifier::protocols::shift::DeferredWiringClaim;

        let (cs, _) = fixture(true)?;
        // A singleton circuit can have recurring row bands with different
        // operation types. Leave a partial band at the end of each kind.
        let mut long = cs.clone();
        for _ in 0..512 {
            long.zero_constraints
                .extend_from_slice(&cs.zero_constraints);
            long.and_constraints.extend_from_slice(&cs.and_constraints);
            long.imul_constraints
                .extend_from_slice(&cs.imul_constraints);
        }
        let inner = IOPVerifier::new_implicit(Arc::new(families(long.clone(), 1)))
            .map_err(anyhow::Error::msg)?;
        let mut key = WiringKey::setup(&inner)?;
        let words = [Word(17); 8];
        let inputs: Vec<_> = (0..=inner.wiring().hidden_segment().log_len())
            .map(|i| F::new(0x742ccd_u128.wrapping_pow(i as u32 + 3)))
            .collect();
        let claimed = inner.wiring().call_native(&inputs);
        assert_ne!(claimed, F::ZERO);
        let claim = DeferredWiringClaim { inputs, claimed };
        let proof = key.prove(&inner, &words, &claim)?;
        // The empty remainder is encoded only if the tile reduction ran.
        assert_eq!(crate::wiring_proof::split(proof.clone())?.0, [0]);
        key.release_plan();
        drop(inner);
        key.verify(&words, &claim, proof.clone())?;
        // Same counts and dimensions, different pattern in one band.
        long.and_constraints.swap(1, 2);
        let other =
            IOPVerifier::new_implicit(Arc::new(families(long, 1))).map_err(anyhow::Error::msg)?;
        assert!(
            WiringKey::setup(&other)?
                .verify(&words, &claim, proof)
                .is_err()
        );
        Ok(())
    }

    #[cfg(feature = "preprocessed-wiring")]
    #[test]
    fn preprocessed_wiring_block_boundaries() -> Result<()> {
        use binius_field::{Field, util::FieldFn};
        use binius_verifier::protocols::shift::DeferredWiringClaim;
        let words = [Word(7); 8];
        // 40 terms per copy. Exercise an exact multiple and a partial final block.
        for copies in [64, 65] {
            let (cs, _) = fixture(false)?;
            let inner = IOPVerifier::new_implicit(Arc::new(families(cs, copies)))
                .map_err(anyhow::Error::msg)?;
            let mut key = WiringKey::setup_with_target(&inner, 9)?;
            let inputs: Vec<F> = (0..=inner.wiring().hidden_segment().log_len())
                .map(|i| F::new(0xabcde * (i + 2) as u128))
                .collect();
            let claimed = inner.wiring().call_native(&inputs);
            let claim = DeferredWiringClaim { inputs, claimed };
            let proof = key.prove(&inner, &words, &claim)?;
            key.release_plan();
            drop(inner); // No matrix or address layout is available to the checker.
            key.verify(&words, &claim, proof.clone())?;
            let boundary = 24 + u64::from_le_bytes(proof[16..24].try_into()?) as usize;
            assert!(boundary + 24 < proof.len());
            let mut bad = proof.clone();
            bad[0] ^= 1;
            bad[boundary] ^= 1; // sum unchanged
            assert!(key.verify(&words, &claim, bad).is_err());
            let mut bad = proof.clone();
            bad[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
            assert!(key.verify(&words, &claim, bad).is_err());
            let mut bad = proof.clone();
            bad.rotate_left(boundary);
            assert!(key.verify(&words, &claim, bad).is_err());
            assert!(
                key.verify(&words, &claim, proof[..boundary].to_vec())
                    .is_err()
            );
            let mut wrong = claim.clone();
            wrong.claimed += F::ONE;
            assert!(key.verify(&words, &wrong, proof).is_err());
        }
        Ok(())
    }

    #[cfg(feature = "preprocessed-wiring")]
    #[test]
    fn preprocessed_wiring_closes_joint_proof() -> Result<()> {
        let (cs, witness) = fixture(true)?;
        let words: [Word; 8] = witness.inout().try_into()?;
        let v = Verifier::from_section6(families(cs.clone(), 1))?;
        let proof = Prover::new(&v)?.prove(&v, &witness)?;
        let independent = Verifier::from_section6(families(cs.clone(), 1))?.into_online()?;
        assert!(independent.inner.implicit().is_none());
        assert!(!independent.outer.has_wiring());
        assert!(Prover::new(&independent).is_err());
        independent.verify_section6(&words, proof.clone())?;
        let (joint, mut sparse) = crate::wiring_proof::split(proof.clone())?;
        // Check exactly the same masked proof against the direct path,
        // keeping implicit templates and public words identical.
        let direct = Verifier::compact_templates(families(cs, 1))?;
        direct.verify_collection(&words, joint.clone())?;
        assert!(direct.verify_section6(&words, proof.clone()).is_err());
        assert!(direct.into_online().is_err());
        assert!(
            independent
                .verify_collection(&words, joint.clone())
                .is_err()
        );
        assert!(independent.verify_section6(&words, joint.clone()).is_err());
        let (shift, matrix) = crate::wiring_proof::split(sparse.clone())?;
        for at in [
            0,
            32,
            matrix.len() - 48,
            matrix.len() - 32,
            matrix.len() - 16,
        ] {
            let mut bad = matrix.clone();
            bad[at] ^= 1;
            let extra = crate::wiring_proof::join(shift.clone(), bad)?;
            assert!(
                independent
                    .verify_section6(&words, crate::wiring_proof::join(joint.clone(), extra)?)
                    .is_err()
            );
        }
        sparse[32] ^= 1;
        assert!(
            independent
                .verify_section6(&words, crate::wiring_proof::join(joint, sparse)?)
                .is_err()
        );
        let mut wrong = words;
        wrong[0].0 ^= 1;
        assert!(independent.verify_section6(&wrong, proof.clone()).is_err());
        let mut malformed = proof;
        malformed.extend(u64::MAX.to_le_bytes());
        assert!(independent.verify_section6(&words, malformed).is_err());
        Ok(())
    }

    #[cfg(feature = "outer-blake3")]
    #[test]
    fn reject_mixed_outer_hashes_below_frame() -> Result<()> {
        use binius_hash::{Blake3HashSuite, Sha256HashSuite};
        use binius_transcript::fiat_shamir::HasherChallenger;
        type Blake3Challenger =
            HasherChallenger<<Blake3HashSuite as binius_hash::HashSuite>::LeafHash>;
        let (cs, witness) = fixture(true)?;
        let blake = ZKVerifier::<Blake3HashSuite>::setup(cs.clone(), LOG_RATE)?;
        let sha = ZKVerifier::<Sha256HashSuite>::setup(cs.clone(), LOG_RATE)?;
        let verifier = Verifier::new(cs)?;
        let proof = Prover::new(&verifier)?.prove(&verifier, &witness)?;
        let words: [Word; 8] = witness.inout().try_into()?;
        let mut good = VerifierTranscript::new(Blake3Challenger::default(), proof.clone());
        blake.verify(&words, &mut good)?;
        good.finalize()?;

        let mut wrong_tree = VerifierTranscript::new(Blake3Challenger::default(), proof.clone());
        assert!(sha.verify(&words, &mut wrong_tree).is_err());
        let mut wrong_fs =
            VerifierTranscript::new(binius_verifier::config::StdChallenger::default(), proof);
        assert!(blake.verify(&words, &mut wrong_fs).is_err());
        Ok(())
    }

    #[test]
    fn native_single_matches_standard_zk_verifier() -> Result<()> {
        for with_imul in [false, true] {
            let (cs, witness) = fixture(with_imul)?;
            let standard = ZKVerifier::<OuterHashSuite>::setup(cs.clone(), LOG_RATE)?;
            let verifier = Verifier::new(cs)?;
            let prover = Prover::new(&verifier)?;
            let proof = prover.prove(&verifier, &witness)?;
            let words: [Word; 8] = witness.inout().try_into()?;
            verifier.verify_collection(&words, proof.clone())?;
            let mut transcript = VerifierTranscript::new(OuterChallenger::default(), proof);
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
