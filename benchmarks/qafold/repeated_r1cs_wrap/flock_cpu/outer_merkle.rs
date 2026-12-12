//! A prover-only memory policy for the joint masked BaseFold opening.
//! Keep Binius's exact codewords and randomness. By default, drop every
//! tree after committing and rebuild it from the same masked codeword on
//! opening. PARCOMM_OUTER_TREE_CACHE_BYTES optionally retains whole trees
//! that fit the remaining budget. This bounds retained node buffers only,
//! excluding temporary trees and codewords. No reconstructed root is sent.
use binius_core::Word;
use binius_field::{Ghash128b as F, PackedField};
use binius_hash::StdHashSuite;
use binius_iop::merkle_tree::MerkleTreeScheme;
use binius_iop_prover::{
    channel::grinding::GrindingProverChannel,
    merkle_channel::{
        MerkleIPProverChannel, ProverMerkleCommitment, ProverMerkleTranscriptChannel,
    },
    merkle_tree::{MerkleTreeProver, ProverDigest, prover::BinaryMerkleTreeProver},
};
use binius_ip_prover::channel::{IPProverChannel, WordIPProverChannel};
use binius_math::FieldSlice;
use binius_transcript::ProverTranscript;
use binius_utils::rayon::prelude::*;
use binius_verifier::config::StdChallenger;
use std::time::{Duration, Instant};

type Transcript = ProverTranscript<StdChallenger>;
type Standard<'a> =
    ProverMerkleTranscriptChannel<&'a mut Transcript, StdChallenger, F, StdHashSuite>;
type Tree = BinaryMerkleTreeProver<F, StdHashSuite>;

pub(crate) struct OuterMerkle<'a> {
    transcript: &'a mut Transcript,
    recompute: bool,
    cache_remaining: usize,
    cut_log: Option<usize>,
    profile: Option<TreeProfile>,
}

// Optional per-proof diagnostics. Exclude temporary allocation teardown and
// transcript writes from both hash timings. Never record leaves or indices.
struct TreeProfile {
    budget: usize,
    build: Duration,
    rebuild: Duration,
    node_bytes: u128,
    cached_bytes: usize,
    rebuilt_bytes: u128,
}

impl Drop for TreeProfile {
    fn drop(&mut self) {
        eprintln!(
            "merkle_build_s={:.9} merkle_rebuild_s={:.9} merkle_node_bytes={} merkle_cached_bytes={} merkle_rebuilt_bytes={} merkle_cache_limit_bytes={}",
            self.build.as_secs_f64(),
            self.rebuild.as_secs_f64(),
            self.node_bytes,
            self.cached_bytes,
            self.rebuilt_bytes,
            self.budget,
        );
    }
}

// Root first, then the complete layers down to and including the cut.
// A hit subtree supplies the lower authentication path. Repeated queries
// share construction, but their transcript entries remain in original order.
pub(crate) struct Cap {
    log: usize,
    nodes: Box<[ProverDigest<F, Tree>]>,
}

impl Cap {
    fn layer(&self, level: usize) -> &[ProverDigest<F, Tree>] {
        &self.nodes[(1 << level) - 1..(2 << level) - 1]
    }
}

pub(crate) enum Handle {
    Cached(ProverMerkleCommitment<<Tree as MerkleTreeProver<F>>::Committed>),
    Recompute {
        root: ProverDigest<F, Tree>,
        cap: Option<Cap>,
        depth: usize,
        log_leaf_size: usize,
    },
}

impl<'a> OuterMerkle<'a> {
    pub(crate) fn new(transcript: &'a mut Transcript, recompute: bool) -> Self {
        let budget = if recompute {
            std::env::var("PARCOMM_OUTER_TREE_CACHE_BYTES")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0)
        } else {
            0
        };
        Self::with_cache(
            transcript,
            recompute,
            budget,
            recompute && std::env::var("PARCOMM_OUTER_TREE_PROFILE").ok().as_deref() == Some("1"),
        )
    }

    fn with_cache(
        transcript: &'a mut Transcript,
        recompute: bool,
        budget: usize,
        profile: bool,
    ) -> Self {
        Self {
            transcript,
            recompute,
            cache_remaining: budget,
            cut_log: std::env::var("PARCOMM_CUT_LOG")
                .ok()
                .and_then(|x| x.parse().ok())
                .filter(|&x| (3..=18).contains(&x)),
            profile: profile.then(|| TreeProfile {
                budget,
                build: Duration::ZERO,
                rebuild: Duration::ZERO,
                node_bytes: 0,
                cached_bytes: 0,
                rebuilt_bytes: 0,
            }),
        }
    }

    fn standard(&mut self) -> Standard<'_> {
        Standard::new(&mut *self.transcript)
    }
}

impl IPProverChannel<F> for OuterMerkle<'_> {
    fn send_one(&mut self, value: F) {
        self.transcript.send_one(value);
    }
    fn send_many(&mut self, values: &[F]) {
        self.transcript.send_many(values);
    }
    fn observe_one(&mut self, value: F) {
        self.transcript.observe_one(value);
    }
    fn observe_many(&mut self, values: &[F]) {
        self.transcript.observe_many(values);
    }
    fn sample(&mut self) -> F {
        IPProverChannel::sample(self.transcript)
    }
}

impl WordIPProverChannel<F> for OuterMerkle<'_> {
    type Word = Word;
    fn observe_words(&mut self, words: &[Word]) {
        self.standard().observe_words(words);
    }
    fn sample_bits(&mut self, bits: usize) -> Word {
        self.standard().sample_bits(bits)
    }
}

impl GrindingProverChannel for OuterMerkle<'_> {
    fn grind(&mut self, bits: usize) -> u64 {
        self.standard().grind(bits)
    }
}

impl MerkleIPProverChannel<F> for OuterMerkle<'_> {
    type Commitment = Handle;

    fn send_merkle_commitment<P: PackedField<Scalar = F>>(
        &mut self,
        data: FieldSlice<'_, P>,
        leaf_size: usize,
    ) -> Handle {
        if !self.recompute {
            return Handle::Cached(self.standard().send_merkle_commitment(data, leaf_size));
        }
        assert!(leaf_size.is_power_of_two() && leaf_size <= data.len());
        let log_leaf_size = leaf_size.ilog2() as usize;
        let start = self.profile.as_ref().map(|_| Instant::now());
        let (commitment, tree) = Tree::new().commit_field_buffer(data, log_leaf_size);
        // The pinned BinaryMerkleTree owns a single contiguous node vector.
        // Charge its capacity, including leaf digests and any spare slots.
        // All retained oracles coexist until the joint query phase.
        let bytes = tree.inner_nodes.capacity() * size_of::<ProverDigest<F, Tree>>();
        if let (Some(profile), Some(start)) = (&mut self.profile, start) {
            profile.build += start.elapsed();
            profile.node_bytes += bytes as u128;
        }
        self.transcript.message().write(&commitment.root);
        // Prefer one cap per large tree over consuming the budget on the first oracle.
        let cap = self
            .cut_log
            .filter(|&k| {
                commitment.depth >= k + 2
                    && ((2usize << k) - 1) * size_of::<ProverDigest<F, Tree>>()
                        <= self.cache_remaining
            })
            .map(|log| {
                let mut nodes = Vec::with_capacity((2 << log) - 1);
                for level in 0..=log {
                    nodes.extend_from_slice(tree.layer(level).unwrap());
                }
                let nodes = nodes.into_boxed_slice();
                let used = std::mem::size_of_val(&*nodes);
                self.cache_remaining -= used;
                if let Some(stats) = &mut self.profile {
                    stats.cached_bytes += used;
                }
                Cap { log, nodes }
            });
        if cap.is_none() && bytes <= self.cache_remaining {
            self.cache_remaining -= bytes;
            if let Some(profile) = &mut self.profile {
                profile.cached_bytes += bytes;
            }
            return Handle::Cached(ProverMerkleCommitment::new(
                tree,
                commitment.depth,
                log_leaf_size,
            ));
        }
        Handle::Recompute {
            root: commitment.root,
            cap,
            depth: commitment.depth,
            log_leaf_size,
        }
    }

    fn send_openings<P: PackedField<Scalar = F>>(
        &mut self,
        commitment: &Handle,
        data: FieldSlice<'_, P>,
        indices: &[Word],
    ) {
        match commitment {
            Handle::Cached(tree) => self.standard().send_openings(tree, data, indices),
            Handle::Recompute {
                root,
                cap,
                depth,
                log_leaf_size,
            } => {
                assert_eq!(data.log_len(), depth + log_leaf_size);
                let start = self.profile.as_ref().map(|_| Instant::now());
                if let Some(cap) = cap {
                    let prover = Tree::new();
                    let layer = prover.scheme().optimal_verify_layer(indices.len(), *depth);
                    let low = depth - cap.log;
                    let mut hits = indices
                        .iter()
                        .map(|i| {
                            let index = i.as_u64() as usize;
                            assert!(index < (1usize << depth));
                            index >> low
                        })
                        .collect::<Vec<_>>();
                    hits.sort_unstable();
                    hits.dedup();
                    // A dense query or a deeper verification layer uses the standard path.
                    if layer <= cap.log && hits.len() <= (1 << (cap.log - 1)) {
                        assert_eq!(cap.nodes[0], *root);
                        let subtrees = hits
                            .par_iter()
                            .map(|&index| {
                                let part = data.chunk(low + log_leaf_size, index);
                                let (local, subtree) =
                                    Tree::new().commit_field_buffer(part, *log_leaf_size);
                                assert_eq!(
                                    local.root,
                                    cap.layer(cap.log)[index],
                                    "changed masked subtree"
                                );
                                subtree
                            })
                            .collect::<Vec<_>>();
                        if let (Some(stats), Some(start)) = (&mut self.profile, start) {
                            stats.rebuild += start.elapsed();
                            stats.rebuilt_bytes += subtrees
                                .iter()
                                .map(|t| {
                                    (t.inner_nodes.capacity() * size_of::<ProverDigest<F, Tree>>())
                                        as u128
                                })
                                .sum::<u128>();
                        }
                        let mut advice = self.transcript.decommitment();
                        advice.write_slice(cap.layer(layer));
                        for word in indices {
                            let index = word.as_u64() as usize;
                            let part = index >> low;
                            let local = &subtrees[hits.binary_search(&part).unwrap()];
                            advice.write_scalar_iter(
                                data.chunk(*log_leaf_size, index).iter_scalars(),
                            );
                            prover.prove_opening(local, 0, index & ((1 << low) - 1), &mut advice);
                            for level in (layer + 1..=cap.log).rev() {
                                advice.write(&cap.layer(level)[(index >> (depth - level)) ^ 1]);
                            }
                        }
                        return;
                    }
                }
                let (rebuilt, tree) = Tree::new().commit_field_buffer(data, *log_leaf_size);
                if let (Some(profile), Some(start)) = (&mut self.profile, start) {
                    profile.rebuild += start.elapsed();
                    profile.rebuilt_bytes +=
                        (tree.inner_nodes.capacity() * size_of::<ProverDigest<F, Tree>>()) as u128;
                }
                assert!(
                    rebuilt.root == *root,
                    "outer Merkle codeword changed before opening"
                );
                let handle = ProverMerkleCommitment::new(tree, *depth, *log_leaf_size);
                // The standard writer handles optimal verification layers,
                // repeated indices, path order and decommitment framing.
                self.standard().send_openings(&handle, data, indices);
            }
        }
    }

    fn send_committed_vector<P: PackedField<Scalar = F>>(
        &mut self,
        commitment: &Handle,
        data: FieldSlice<'_, P>,
    ) {
        match commitment {
            Handle::Cached(tree) => self.standard().send_committed_vector(tree, data),
            Handle::Recompute {
                depth,
                log_leaf_size,
                ..
            } => {
                assert_eq!(data.log_len(), depth + log_leaf_size);
                // The full vector is its own opening. The verifier rehashes it.
                self.transcript
                    .decommitment()
                    .write_scalar_iter(data.iter_scalars());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use binius_field::PackedGhash2x128b as P;
    use binius_math::FieldBuffer;

    fn exercise<C: MerkleIPProverChannel<F, Word = Word> + GrindingProverChannel>(
        mut channel: C,
    ) -> (F, Word) {
        let scalars: Vec<_> = (1..=512).map(F::new).collect();
        let data = FieldBuffer::<P, _>::from_values(&scalars);
        let short = FieldBuffer::<P, _>::from_values(&scalars[128..192]);
        channel.observe_words(&[Word(4), Word(7)]);
        channel.send_many(&scalars[0..2]);
        channel.observe_many(&scalars[2..6]);
        channel.send_one(scalars[6]);
        channel.observe_one(scalars[7]);
        assert_eq!(channel.grind(0), 0);
        let first = channel.send_merkle_commitment(data.as_view(), 2);
        let second = channel.send_merkle_commitment(short.as_view(), 4);
        let index = channel.sample_bits(8);
        channel.send_openings(&second, short.as_view(), &[Word(15), Word(0)]);
        channel.send_openings(&first, data.as_view(), &[index, Word(255), index, Word(0)]);
        channel.send_committed_vector(&second, short.as_view());
        (channel.sample(), index)
    }

    #[test]
    fn rebuilt_and_cached_trees_match_standard_transcript_and_challenges() {
        let mut reference = Transcript::new(StdChallenger::default());
        let challenges = exercise(Standard::new(&mut reference));
        let proof = reference.finalize();
        // With 31 digests only the second tree (16 leaves) fits. At 511
        // digests only the first fits. Both cases must preserve query order.
        for (recompute, digests) in [(true, 0), (true, 31), (true, 511), (true, 542), (false, 0)] {
            let mut transcript = Transcript::new(StdChallenger::default());
            let budget = digests * size_of::<ProverDigest<F, Tree>>();
            assert_eq!(
                exercise(OuterMerkle::with_cache(
                    &mut transcript,
                    recompute,
                    budget,
                    false
                )),
                challenges
            );
            assert_eq!(transcript.finalize(), proof);
        }
    }

    #[test]
    fn cap_matches_reference_including_duplicate_nonmonotone_queries() {
        let values: Vec<_> = (0..16384).map(F::new).collect();
        let data = FieldBuffer::<P, _>::from_values(&values);
        let mut expected = Transcript::new(StdChallenger::default());
        let mut actual = Transcript::new(StdChallenger::default());
        {
            let mut standard = Standard::new(&mut expected);
            let mut compared = OuterMerkle::with_cache(&mut actual, true, 4096, true);
            compared.cut_log = Some(6);
            let queries = [
                Word(4095),
                Word(0),
                Word(90),
                Word(91),
                Word(4095),
                Word(2011),
            ];
            let left = standard.send_merkle_commitment(data.as_view(), 2);
            let right = compared.send_merkle_commitment(data.as_view(), 2);
            assert!(matches!(&right, Handle::Recompute { cap: Some(_), .. }));
            standard.send_openings(&left, data.as_view(), &queries);
            compared.send_openings(&right, data.as_view(), &queries);
            let stats = compared.profile.as_ref().unwrap();
            assert_eq!(stats.cached_bytes, 127 * 32);
            assert!(stats.rebuilt_bytes > 0 && stats.rebuilt_bytes < stats.node_bytes / 8);
            let dense = (0..4096).map(Word).collect::<Vec<_>>();
            standard.send_openings(&left, data.as_view(), &dense);
            compared.send_openings(&right, data.as_view(), &dense);
        }
        assert_eq!(actual.finalize(), expected.finalize());
    }

    #[test]
    fn oversized_trees_leave_room_for_smaller_ones_and_never_exceed_budget() {
        let mut transcript = Transcript::new(StdChallenger::default());
        let bytes = size_of::<ProverDigest<F, Tree>>();
        let budget = 2 * 31 * bytes - 1;
        let mut channel = OuterMerkle::with_cache(&mut transcript, true, budget, true);
        let data = FieldBuffer::<P, _>::from_values(&[F::new(9); 64]);
        let large = channel.send_merkle_commitment(data.as_view(), 2);
        assert!(matches!(large, Handle::Recompute { .. }));
        assert_eq!(channel.cache_remaining, budget);
        let small = channel.send_merkle_commitment(data.as_view(), 4);
        assert!(matches!(small, Handle::Cached(_)));
        assert_eq!(channel.cache_remaining, 31 * bytes - 1);
        let other = channel.send_merkle_commitment(data.as_view(), 4);
        assert!(matches!(other, Handle::Recompute { .. }));
        channel.send_openings(&small, data.as_view(), &[Word(2)]);
        channel.send_openings(&large, data.as_view(), &[Word(2)]);
        channel.send_committed_vector(&other, data.as_view());
        let profile = channel.profile.as_ref().unwrap();
        assert_eq!(profile.cached_bytes, 31 * bytes);
        assert_eq!(profile.node_bytes, ((63 + 31 + 31) * bytes) as u128);
        assert_eq!(profile.rebuilt_bytes, (63 * bytes) as u128);
    }

    #[test]
    #[should_panic(expected = "outer Merkle codeword changed before opening")]
    fn changed_codeword_cannot_be_reopened() {
        let mut transcript = Transcript::new(StdChallenger::default());
        let mut channel = OuterMerkle::with_cache(&mut transcript, true, 0, false);
        let original = FieldBuffer::<P, _>::from_values(&[F::new(9); 64]);
        let changed = FieldBuffer::<P, _>::from_values(&[F::new(7); 64]);
        let handle = channel.send_merkle_commitment(original.as_view(), 2);
        assert!(matches!(handle, Handle::Recompute { .. }));
        channel.send_openings(&handle, changed.as_view(), &[Word(0)]);
    }
}
