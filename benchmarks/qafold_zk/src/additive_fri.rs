//! Policy shared by the outer prover and verifier. BaseFold compiles MLE
//! claims to batched additive FRI over the binary Gao–Mateer domain.
//! The mask in each round protects the FRI folds. The q fresh pad symbols
//! hide the queried evaluations. Neither replaces the wrapper message pads.
use anyhow::{Result, ensure};
use binius_field::{Ghash128b as F, arch::OptimalPackedB128 as Packed};
#[cfg(feature = "outer-blake3")]
pub(crate) use binius_hash::Blake3HashSuite as OuterHashSuite;
#[cfg(not(feature = "outer-blake3"))]
pub(crate) use binius_hash::Sha256HashSuite as OuterHashSuite;
pub(crate) type OuterChallenger = binius_transcript::fiat_shamir::HasherChallenger<
    <OuterHashSuite as binius_hash::HashSuite>::LeafHash,
>;
pub const HASH_NAME: &str = if cfg!(feature = "outer-blake3") {
    "blake3-256"
} else {
    "sha256"
};
use binius_iop::{
    basefold::compiler::BaseFoldVerifierCompiler, channel::OracleSchedule,
    fri::calculate_n_test_queries, merkle_tree::BinaryMerkleTreeScheme,
};
use binius_iop_prover::basefold::compiler::BaseFoldProverCompiler;
use binius_math::ntt::NeighborsLastMultiThread;
#[cfg(feature = "outer-karatsuba")]
#[path = "windowed.rs"]
mod windowed;
#[cfg(feature = "outer-karatsuba")]
type ProverDomain = windowed::WindowedDomain;
#[cfg(not(feature = "outer-karatsuba"))]
type ProverDomain = binius_math::ntt::domain_context::GaoMateerOnTheFly<F>;
use binius_verifier::SECURITY_BITS;

pub const LOG_RATE: usize = 1;
pub const QUERIES: usize = 232;
pub(crate) type MaskedVerifier = BaseFoldVerifierCompiler<F>;
type Ntt = NeighborsLastMultiThread<ProverDomain>;
pub(crate) type MaskedProver = BaseFoldProverCompiler<Packed, Ntt>;

pub(crate) fn compile(schedule: OracleSchedule) -> Result<MaskedVerifier> {
    ensure!(
        !schedule.specs().is_empty() && schedule.specs().iter().all(|s| s.is_zk && s.len > 0),
        "expected nonempty masked outer oracles"
    );
    // Pin the query budget so a dependency change cannot silently change
    // the hiding policy or the transcript of an existing proof version.
    ensure!(
        calculate_n_test_queries(SECURITY_BITS, LOG_RATE) == QUERIES,
        "changed additive FRI query budget"
    );
    let pcs = BaseFoldVerifierCompiler::new(
        &BinaryMerkleTreeScheme::<F, OuterHashSuite>::new(),
        schedule,
        LOG_RATE,
        QUERIES,
    );
    let fri = pcs.fri_params();
    let dim = fri.rs_code().log_dim();
    ensure!(
        fri.n_test_queries() == QUERIES && fri.rs_code().log_len() == dim + LOG_RATE,
        "invalid additive FRI parameters"
    );
    ensure!(
        pcs.oracle_schedule().rounds().count() == pcs.layouts().len()
            && pcs.layouts().len() == fri.input_oracles().len(),
        "missing encoded round"
    );
    for ((specs, layout), code) in pcs
        .oracle_schedule()
        .rounds()
        .zip(pcs.layouts())
        .zip(fri.input_oracles())
    {
        ensure!(
            layout.is_zk
                && layout.pad_len == QUERIES
                && code.log_early_batch_size == 1
                && code.log_later_batch_size == 0
                && dim.checked_sub(code.log_lift) == Some(layout.log_len),
            "each round must encode the full padded message and one independent mask"
        );
        ensure!(
            specs.len() == layout.block_offsets.len()
                && specs
                    .iter()
                    .zip(&layout.block_offsets)
                    .all(|(spec, &offset)| {
                        (offset << spec.log_msg_len()) + spec.len <= layout.pad().start
                    }),
            "outer witness overlaps query pads"
        );
    }
    Ok(pcs)
}

pub(crate) fn prover(verifier: &MaskedVerifier) -> MaskedProver {
    let context = ProverDomain::generate(verifier.max_log_domain_size());
    let ntt = NeighborsLastMultiThread::new(
        context,
        binius_utils::rayon::current_num_threads().ilog2() as usize,
    );
    BaseFoldProverCompiler::from_verifier_compiler(verifier, ntt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use binius_alloc::GlobalAllocator;
    use binius_field::Field;
    use binius_iop::channel::IOPVerifierChannel;
    use binius_iop::channel::OracleSpec;
    use binius_iop_prover::channel::IOPProverChannel;
    use binius_math::FieldBuffer;
    use binius_transcript::{ProverTranscript, VerifierTranscript};

    #[test]
    fn repeated_openings_randomize_the_commitment_and_bind_the_claim() -> Result<()> {
        // Use exactly the outer recompute channel and the same witness twice.
        // The first 32 bytes are the initial Merkle root. Checking this rather
        // than just the proof rules out randomization confined to the tail.
        const LOG: usize = 12;
        let verifier = compile(OracleSchedule::from_rounds([[OracleSpec::new_zk(
            1 << LOG,
        )]]))?;
        let prover = prover(&verifier);
        let mut witness = FieldBuffer::<Packed>::zeros(LOG);
        let mut selector = FieldBuffer::<Packed>::zeros(LOG);
        let value = F::new(0x75a3);
        witness.set(0, value);
        witness.set(17, F::new(0x3245));
        selector.set(0, F::ONE);
        let open = || {
            let mut transcript = ProverTranscript::new(OuterChallenger::default());
            let merkle = crate::outer_merkle::OuterMerkle::new(&mut transcript, true);
            let mut channel = prover.create_channel(merkle, rand::rng(), GlobalAllocator);
            let oracle = channel.send_oracle(witness.as_view());
            channel.prove_oracle_relation(oracle, selector.clone(), value);
            channel.finish();
            transcript.finalize()
        };
        let verify = |bytes, claim| -> Result<()> {
            let mut transcript = VerifierTranscript::new(OuterChallenger::default(), bytes);
            let mut channel = verifier
                .create_channel_from_transcript::<OuterHashSuite, OuterChallenger, _>(
                    &mut transcript,
                );
            let oracle = channel.recv_oracle(1 << LOG, true)?;
            let eval =
                Box::new(|point: &[F]| point.iter().fold(F::ONE, |acc, &x| acc * (F::ONE + x)));
            channel.verify_oracle_relation(oracle, eval, claim)?;
            channel.finish()?;
            transcript.finalize()?;
            Ok(())
        };
        let first = open();
        let second = open();
        assert_ne!(first[..32], second[..32]);
        verify(first.clone(), value)?;
        verify(second, value)?;
        assert!(verify(first, value + F::ONE).is_err());
        Ok(())
    }

    #[test]
    fn rejects_plain_oracle_even_when_round_is_otherwise_masked() {
        let schedule =
            OracleSchedule::from_rounds([[OracleSpec::new_zk(8192), OracleSpec::new(128)]]);
        assert!(compile(schedule).is_err());
        assert!(compile(OracleSchedule::new()).is_err());
    }

    #[test]
    fn every_round_has_a_query_pad_and_a_separate_mask() {
        let schedule = OracleSchedule::from_rounds([
            vec![OracleSpec::new_zk(8192), OracleSpec::new_zk(64)],
            vec![OracleSpec::new_zk(4096)],
        ]);
        let pcs = compile(schedule).unwrap();
        assert_eq!(pcs.layouts().len(), 2);
        for (layout, code) in pcs.layouts().iter().zip(pcs.fri_params().input_oracles()) {
            assert_eq!(layout.pad().len(), QUERIES);
            assert_eq!(code.log_batch_size(), 1);
        }
    }
}
