//! A prover-only memory policy for the joint masked BaseFold opening.
//! Keep Binius's exact codewords and randomness. By default, drop every
//! tree after committing and rebuild it from the same masked codeword on
//! opening. PARCOMM_OUTER_TREE_CACHE_BYTES optionally retains whole trees
//! that fit the remaining budget. This bounds retained node buffers only,
//! excluding temporary trees and codewords. No reconstructed root is sent.
use crate::additive_fri::{OuterChallenger, OuterHashSuite};
use binius_core::Word;
use binius_field::{Ghash128b as F, PackedField};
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
use std::sync::Arc;
use std::time::{Duration, Instant};

type Transcript = ProverTranscript<OuterChallenger>;
type Standard<'a> =
    ProverMerkleTranscriptChannel<&'a mut Transcript, OuterChallenger, F, OuterHashSuite>;
type Tree = BinaryMerkleTreeProver<F, OuterHashSuite>;

pub(crate) struct OuterMerkle<'a> {
    transcript: &'a mut Transcript,
    recompute: bool,
    cache_remaining: usize,
    cut_log: Option<usize>,
    stream_from: usize,
    profile: Option<TreeProfile>,
}

// Optional per-proof diagnostics. Exclude temporary allocation teardown and
// transcript writes from both hash timings. Never record leaves or indices.
struct TreeProfile {
    budget: usize,
    stream_trees: usize,
    build: Duration,
    rebuild: Duration,
    node_bytes: u128,
    cached_bytes: usize,
    rebuilt_bytes: u128,
}

impl Drop for TreeProfile {
    fn drop(&mut self) {
        eprintln!(
            "merkle_stream_trees={} merkle_build_s={:.9} merkle_rebuild_s={:.9} merkle_node_bytes={} merkle_cached_bytes={} merkle_rebuilt_bytes={} merkle_cache_limit_bytes={}",
            self.stream_trees,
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

// A partition is a contiguous power-of-two range of leaves. Keep only
// its top layers and drop its node buffer before moving to the next range.
// No packed field element or digest is reserialized as a synthetic leaf.
fn build_cap<P: PackedField<Scalar = F>>(
    data: FieldSlice<'_, P>,
    log_leaf_size: usize,
    cut: usize,
) -> Cap {
    use binius_hash::{CompressionFunction, HashSuite};

    let depth = data.log_len() - log_leaf_size;
    assert!(cut <= depth);
    let split = depth.saturating_sub(18).clamp(6, 11).min(cut);
    let part_log = data.log_len() - split;
    let kept = cut - split;
    let pieces: Vec<_> = (0..1usize << split)
        .into_par_iter()
        .map(|part| {
            let (_, tree) =
                Tree::new().commit_field_buffer(data.chunk(part_log, part), log_leaf_size);
            let mut top = Vec::with_capacity((2 << kept) - 1);
            for level in 0..=kept {
                top.extend_from_slice(tree.layer(level).unwrap());
            }
            top
        })
        .collect();
    // Merge the saved layers in global breadth-first order. All new
    // parents use exactly the compression function of the selected suite.
    let mut nodes = vec![ProverDigest::<F, Tree>::default(); (2 << cut) - 1];
    for level in 0..=kept {
        let width = 1 << level;
        let base = (width << split) - 1;
        for (part, piece) in pieces.iter().enumerate() {
            let start = base + part * width;
            nodes[start..start + width].copy_from_slice(&piece[width - 1..2 * width - 1]);
        }
    }
    let hash = <OuterHashSuite as HashSuite>::Compression::default();
    for i in (0..(1 << split) - 1).rev() {
        nodes[i] = hash.compress([nodes[2 * i + 1], nodes[2 * i + 2]]);
    }
    Cap {
        log: cut,
        nodes: nodes.into_boxed_slice(),
    }
}

impl Cap {
    fn layer(&self, level: usize) -> &[ProverDigest<F, Tree>] {
        &self.nodes[(1 << level) - 1..(2 << level) - 1]
    }
}

type RetainedTree = ProverMerkleCommitment<<Tree as MerkleTreeProver<F>>::Committed>;

#[derive(Clone)]
pub(crate) enum Handle {
    Cached(Arc<RetainedTree>, usize),
    Recompute {
        root: ProverDigest<F, Tree>,
        cap: Option<Arc<Cap>>,
        depth: usize,
        log_leaf_size: usize,
    },
}

impl Handle {
    pub(crate) fn retained_bytes(&self) -> usize {
        match self {
            Self::Cached(_, bytes) => *bytes,
            Self::Recompute { cap, .. } => {
                cap.as_ref().map_or(0, |c| std::mem::size_of_val(&*c.nodes))
            }
        }
    }
}

impl<'a> OuterMerkle<'a> {
    /// Account for the shared tree once, just as a fresh send would do.
    pub(crate) fn replay_index_root(&mut self, root: &[u8; 32], handle: &Handle) {
        self.transcript.message().write_bytes(root);
        self.cache_remaining = self.cache_remaining.saturating_sub(handle.retained_bytes());
    }

    pub(crate) fn new(transcript: &'a mut Transcript, recompute: bool) -> Self {
        let budget = if recompute {
            std::env::var("PARCOMM_OUTER_TREE_CACHE_BYTES")
                .map_or(32 << 20, |s| s.parse().unwrap_or(0))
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
            stream_from: if std::env::var("PARCOMM_STREAM_CAP").as_deref() == Ok("0") {
                usize::MAX
            } else {
                20
            },
            cut_log: std::env::var("PARCOMM_CUT_LOG")
                .map_or(Some(12), |x| x.parse().ok())
                .filter(|&x| (3..=18).contains(&x)),
            profile: profile.then(|| TreeProfile {
                budget,
                stream_trees: 0,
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
            // The standard channel does not expose its allocation. Its trees
            // are never eligible for the bounded public index cache.
            return Handle::Cached(
                Arc::new(self.standard().send_merkle_commitment(data, leaf_size)),
                usize::MAX,
            );
        }
        assert!(leaf_size.is_power_of_two() && leaf_size <= data.len());
        let log_leaf_size = leaf_size.ilog2() as usize;
        let start = self.profile.as_ref().map(|_| Instant::now());
        let depth = data.log_len() - log_leaf_size;
        if let Some(log) = self.cut_log.filter(|&k| {
            depth >= self.stream_from
                && depth >= k + 2
                && ((2usize << k) - 1) * size_of::<ProverDigest<F, Tree>>() <= self.cache_remaining
        }) {
            let cap = build_cap(data, log_leaf_size, log);
            let root = cap.nodes[0];
            let used = std::mem::size_of_val(&*cap.nodes);
            self.cache_remaining -= used;
            if let (Some(profile), Some(start)) = (&mut self.profile, start) {
                profile.build += start.elapsed();
                profile.cached_bytes += used;
                profile.stream_trees += 1;
                // Count all logical nodes, independent of their lifetimes.
                profile.node_bytes +=
                    ((2u128 << depth) - 1) * size_of::<ProverDigest<F, Tree>>() as u128;
            }
            self.transcript.message().write(&root);
            return Handle::Recompute {
                root,
                cap: Some(Arc::new(cap)),
                depth,
                log_leaf_size,
            };
        }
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
            return Handle::Cached(
                Arc::new(ProverMerkleCommitment::new(
                    tree,
                    commitment.depth,
                    log_leaf_size,
                )),
                bytes,
            );
        }
        Handle::Recompute {
            root: commitment.root,
            cap: cap.map(Arc::new),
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
            Handle::Cached(tree, _) => self.standard().send_openings(tree, data, indices),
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
            Handle::Cached(tree, _) => self.standard().send_committed_vector(tree, data),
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
        let mut reference = Transcript::new(OuterChallenger::default());
        let challenges = exercise(Standard::new(&mut reference));
        let proof = reference.finalize();
        // With 31 digests only the second tree (16 leaves) fits. At 511
        // digests only the first fits. Both cases must preserve query order.
        for (recompute, digests) in [(true, 0), (true, 31), (true, 511), (true, 542), (false, 0)] {
            let mut transcript = Transcript::new(OuterChallenger::default());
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
    fn stream_cap_matches_full_tree_transcript() {
        // Cover both split == cut and a retained subtree with multiple layers.
        let values: Vec<_> = (0..1u128 << 17)
            .map(|i| F::new(i.wrapping_mul(0x72ff12ddead91234)))
            .collect();
        let data = FieldBuffer::<P, _>::from_values(&values);
        for (leaf_log, cut) in [(0, 5), (1, 11), (2, 8), (5, 9)] {
            let depth = data.log_len() - leaf_log;
            let (_, full) = Tree::new().commit_field_buffer(data.as_view(), leaf_log);
            let cap = build_cap(data.as_view(), leaf_log, cut);
            for level in 0..=cut {
                assert_eq!(full.layer(level).unwrap(), cap.layer(level));
            }
            let mut reference = Transcript::new(OuterChallenger::default());
            let mut candidate = Transcript::new(OuterChallenger::default());
            let n = 1u64 << depth;
            let queries = [Word(n - 1), Word(0), Word(n / 2), Word(1), Word(n - 1)];
            let mut standard = Standard::new(&mut reference);
            let left = standard.send_merkle_commitment(data.as_view(), 1 << leaf_log);
            let mut alternate = OuterMerkle::with_cache(&mut candidate, true, 1 << 20, true);
            alternate.cut_log = Some(cut);
            alternate.stream_from = depth;
            let right = alternate.send_merkle_commitment(data.as_view(), 1 << leaf_log);
            assert_eq!(alternate.profile.as_ref().unwrap().stream_trees, 1);
            assert_eq!(
                alternate.cache_remaining,
                (1 << 20) - (2usize.pow(cut as u32 + 1) - 1) * 32
            );
            assert_eq!(standard.sample_bits(depth), alternate.sample_bits(depth));
            standard.send_openings(&left, data.as_view(), &queries);
            alternate.send_openings(&right, data.as_view(), &queries);
            assert_eq!(reference.finalize(), candidate.finalize());
        }
    }

    #[test]
    #[should_panic(expected = "changed masked subtree")]
    fn stream_cap_rejects_changed_subtree() {
        let data = FieldBuffer::<P, _>::from_values(&[F::new(31); 4096]);
        let other = FieldBuffer::<P, _>::from_values(&[F::new(32); 4096]);
        let mut transcript = Transcript::new(OuterChallenger::default());
        let mut c = OuterMerkle::with_cache(&mut transcript, true, 1 << 20, false);
        c.cut_log = Some(7);
        c.stream_from = 10;
        let h = c.send_merkle_commitment(data.as_view(), 2);
        c.send_openings(&h, other.as_view(), &[Word(0)]);
    }

    #[test]
    fn cap_matches_reference_including_duplicate_nonmonotone_queries() {
        let values: Vec<_> = (0..16384).map(F::new).collect();
        let data = FieldBuffer::<P, _>::from_values(&values);
        let mut expected = Transcript::new(OuterChallenger::default());
        let mut actual = Transcript::new(OuterChallenger::default());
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
        let mut transcript = Transcript::new(OuterChallenger::default());
        let bytes = size_of::<ProverDigest<F, Tree>>();
        let budget = 2 * 31 * bytes - 1;
        let mut channel = OuterMerkle::with_cache(&mut transcript, true, budget, true);
        let data = FieldBuffer::<P, _>::from_values(&[F::new(9); 64]);
        let large = channel.send_merkle_commitment(data.as_view(), 2);
        assert!(matches!(large, Handle::Recompute { .. }));
        assert_eq!(channel.cache_remaining, budget);
        let small = channel.send_merkle_commitment(data.as_view(), 4);
        assert!(matches!(small, Handle::Cached(..)));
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
        let mut transcript = Transcript::new(OuterChallenger::default());
        let mut channel = OuterMerkle::with_cache(&mut transcript, true, 0, false);
        let original = FieldBuffer::<P, _>::from_values(&[F::new(9); 64]);
        let changed = FieldBuffer::<P, _>::from_values(&[F::new(7); 64]);
        let handle = channel.send_merkle_commitment(original.as_view(), 2);
        assert!(matches!(handle, Handle::Recompute { .. }));
        channel.send_openings(&handle, changed.as_view(), &[Word(0)]);
    }
}
