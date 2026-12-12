//! A prover-only memory policy for the joint masked BaseFold opening.
//! Keep Binius's exact codewords and randomness. By default, drop every
//! tree after committing and rebuild it from the same masked codeword on
//! opening. PARCOMM_OUTER_TREE_CACHE_BYTES optionally retains whole trees
//! or the upper layers of oversized trees. This bounds retained nodes only,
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
type Nodes = <Tree as MerkleTreeProver<F>>::Committed;
type Digest = ProverDigest<F, Tree>;

// A depth-14 cap costs just under 1 MiB at 32 bytes per digest. Keep at
// least 1024 subtree roots for sparse openings, and omit at least two
// bottom layers so a cap takes at most a quarter of the full tree.
const MIN_CAP_DEPTH: usize = 10;
const MAX_CAP_DEPTH: usize = 14;

pub(crate) struct OuterMerkle<'a> {
    transcript: &'a mut Transcript,
    recompute: bool,
    cache_remaining: usize,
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
    cap_bytes: usize,
    rebuilt_bytes: u128,
}

impl Drop for TreeProfile {
    fn drop(&mut self) {
        eprintln!(
            "merkle_build_s={:.9} merkle_rebuild_s={:.9} merkle_node_bytes={} merkle_cached_bytes={} merkle_rebuilt_bytes={} merkle_cache_limit_bytes={} merkle_cap_bytes={}",
            self.build.as_secs_f64(),
            self.rebuild.as_secs_f64(),
            self.node_bytes,
            self.cached_bytes,
            self.rebuilt_bytes,
            self.budget,
            self.cap_bytes,
        );
    }
}

pub(crate) enum Handle {
    Cached(ProverMerkleCommitment<Nodes>),
    Cap {
        upper: Nodes,
        depth: usize,
        log_leaf_size: usize,
    },
    Recompute {
        root: ProverDigest<F, Tree>,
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
            profile: profile.then(|| TreeProfile {
                budget,
                build: Duration::ZERO,
                rebuild: Duration::ZERO,
                node_bytes: 0,
                cached_bytes: 0,
                cap_bytes: 0,
                rebuilt_bytes: 0,
            }),
        }
    }

    fn standard(&mut self) -> Standard<'_> {
        Standard::new(&mut *self.transcript)
    }

    // The pinned BinaryMerkleTree stores levels contiguously, leaves first.
    // Copy the suffix into its own allocation so no dropped layer stays live.
    fn retain_cap(&mut self, mut tree: Nodes) -> Option<Nodes> {
        let max = MAX_CAP_DEPTH.min(tree.log_len.saturating_sub(2));
        let limit = self.cache_remaining / size_of::<Digest>();
        let depth = (MIN_CAP_DEPTH..=max)
            .rev()
            .find(|&d| (2usize << d) - 1 <= limit)?;
        let count = (2usize << depth) - 1;
        let start = tree.inner_nodes.len() - count;
        tree.inner_nodes = tree.inner_nodes[start..].to_vec();
        tree.log_len = depth;
        let bytes = tree.inner_nodes.capacity() * size_of::<Digest>();
        self.cache_remaining = self.cache_remaining.checked_sub(bytes)?;
        if let Some(profile) = &mut self.profile {
            profile.cached_bytes += bytes;
            profile.cap_bytes += bytes;
        }
        Some(tree)
    }

    fn open_cap<P: PackedField<Scalar = F>>(
        &mut self,
        upper: &Nodes,
        depth: usize,
        log_leaf_size: usize,
        data: FieldSlice<'_, P>,
        indices: &[Word],
    ) {
        assert_eq!(data.log_len(), depth + log_leaf_size);
        let layer = Tree::new()
            .scheme()
            .optimal_verify_layer(indices.len(), depth);
        assert!(layer <= upper.log_len);
        let lower_depth = depth - upper.log_len;
        let mask = (1usize << lower_depth) - 1;
        let roots = upper.layer(upper.log_len).expect("valid cap depth");
        let start = self.profile.as_ref().map(|_| Instant::now());
        let mut ordered: Vec<_> = indices
            .iter()
            .enumerate()
            .map(|(pos, index)| {
                let i = index.as_u64() as usize;
                assert!(i < 1usize << depth);
                (i, pos)
            })
            .collect();
        ordered.sort_unstable();
        let groups: Vec<_> = ordered
            .chunk_by(|left, right| left.0 >> lower_depth == right.0 >> lower_depth)
            .collect();
        // Rebuild each requested subtree once. Each job returns only the
        // requested paths so temporary node arrays die with the job.
        let pieces: Vec<_> = groups
            .par_iter()
            .map(|&group| {
                let block = group[0].0 >> lower_depth;
                let chunk = data.chunk(log_leaf_size + lower_depth, block);
                let (rebuilt, tree) = Tree::new().commit_field_buffer(chunk, log_leaf_size);
                assert!(
                    rebuilt.root == roots[block],
                    "outer Merkle codeword changed before opening"
                );
                let tail = upper.branch(block, layer).expect("valid cap branch");
                let paths: Vec<_> = group
                    .iter()
                    .map(|&(index, pos)| {
                        let mut path = tree.branch(index & mask, 0).expect("valid subtree branch");
                        path.extend_from_slice(&tail);
                        (pos, path)
                    })
                    .collect();
                (tree.inner_nodes.capacity() * size_of::<Digest>(), paths)
            })
            .collect();
        if let (Some(profile), Some(start)) = (&mut self.profile, start) {
            profile.rebuild += start.elapsed();
            profile.rebuilt_bytes += pieces.iter().map(|(n, _)| *n as u128).sum::<u128>();
        }
        let mut paths = vec![Vec::new(); indices.len()];
        for (_, group) in pieces {
            for (pos, path) in group {
                paths[pos] = path;
            }
        }
        // Match ProverMerkleTranscriptChannel::send_openings exactly, with
        // the original query order and multiplicity, even after grouping.
        let mut advice = self.transcript.decommitment();
        advice.write_slice(upper.layer(layer).expect("valid verification layer"));
        for (index, path) in indices.iter().zip(paths) {
            let leaf = data.chunk(log_leaf_size, index.as_u64() as usize);
            advice.write_scalar_iter(leaf.iter_scalars());
            advice.write_slice(&path);
        }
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
        if bytes <= self.cache_remaining {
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
        if let Some(upper) = self.retain_cap(tree) {
            return Handle::Cap {
                upper,
                depth: commitment.depth,
                log_leaf_size,
            };
        }
        Handle::Recompute {
            root: commitment.root,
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
        let (root, depth, log_leaf_size) = match commitment {
            Handle::Cached(tree) => return self.standard().send_openings(tree, data, indices),
            Handle::Cap {
                upper,
                depth,
                log_leaf_size,
            } => {
                // Dense query sets can reach below the retained layers.
                // Bound sparse reconstruction to at most half the leaves.
                if indices.len() <= (1usize << (upper.log_len - 1)) {
                    return self.open_cap(upper, *depth, *log_leaf_size, data, indices);
                }
                (upper.root(), *depth, *log_leaf_size)
            }
            Handle::Recompute {
                root,
                depth,
                log_leaf_size,
            } => (*root, *depth, *log_leaf_size),
        };
        assert_eq!(data.log_len(), depth + log_leaf_size);
        let start = self.profile.as_ref().map(|_| Instant::now());
        let (rebuilt, tree) = Tree::new().commit_field_buffer(data, log_leaf_size);
        if let (Some(profile), Some(start)) = (&mut self.profile, start) {
            profile.rebuild += start.elapsed();
            profile.rebuilt_bytes += (tree.inner_nodes.capacity() * size_of::<Digest>()) as u128;
        }
        assert!(
            rebuilt.root == root,
            "outer Merkle codeword changed before opening"
        );
        let handle = ProverMerkleCommitment::new(tree, depth, log_leaf_size);
        self.standard().send_openings(&handle, data, indices);
    }

    fn send_committed_vector<P: PackedField<Scalar = F>>(
        &mut self,
        commitment: &Handle,
        data: FieldSlice<'_, P>,
    ) {
        match commitment {
            Handle::Cached(tree) => self.standard().send_committed_vector(tree, data),
            Handle::Cap {
                depth,
                log_leaf_size,
                ..
            }
            | Handle::Recompute {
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
    fn cap_matches_standard_for_sparse_dense_and_full_vector_openings() {
        let digest = size_of::<Digest>();
        let cap_bytes = ((2usize << MIN_CAP_DEPTH) - 1) * digest;
        let depth = MIN_CAP_DEPTH + 3;
        let leaves = 1usize << depth;
        let tree_bytes = (2 * leaves - 1) * digest;
        let last = leaves as u64 - 1;
        let sparse = [
            Word(last),
            Word(0),
            Word(last - 1),
            Word(7),
            Word(last),
            Word(80),
        ];
        let dense: Vec<_> = (0..=(1u64 << MIN_CAP_DEPTH)).map(Word).collect();
        for leaf_size in [1, 4] {
            let values: Vec<_> = (0..leaves * leaf_size)
                .map(|i| F::new(i as u128 + 1))
                .collect();
            let data = FieldBuffer::<P, _>::from_values(&values);
            for indices in [sparse.as_slice(), dense.as_slice()] {
                let mut reference = Transcript::new(StdChallenger::default());
                let mut standard = Standard::new(&mut reference);
                let handle = standard.send_merkle_commitment(data.as_view(), leaf_size);
                standard.send_openings(&handle, data.as_view(), indices);
                standard.send_committed_vector(&handle, data.as_view());
                let challenge = standard.sample();
                let expected = reference.finalize();
                for budget in [0, cap_bytes - 1, cap_bytes, tree_bytes] {
                    let mut transcript = Transcript::new(StdChallenger::default());
                    let mut channel = OuterMerkle::with_cache(&mut transcript, true, budget, true);
                    let handle = channel.send_merkle_commitment(data.as_view(), leaf_size);
                    let cap = budget == cap_bytes;
                    assert_eq!(matches!(&handle, Handle::Cap { .. }), cap);
                    assert_eq!(matches!(&handle, Handle::Cached(_)), budget == tree_bytes);
                    channel.send_openings(&handle, data.as_view(), indices);
                    channel.send_committed_vector(&handle, data.as_view());
                    assert_eq!(channel.sample(), challenge);
                    let profile = channel.profile.as_ref().unwrap();
                    assert_eq!(profile.cap_bytes, if cap { cap_bytes } else { 0 });
                    assert_eq!(profile.cached_bytes + channel.cache_remaining, budget);
                    let rebuilt = if budget == tree_bytes {
                        0
                    } else if cap && indices.len() == sparse.len() {
                        // Three distinct blocks of eight leaves, including
                        // two indices in the last block and one duplicate.
                        3 * (2 * 8 - 1) * digest
                    } else {
                        tree_bytes
                    };
                    assert_eq!(profile.rebuilt_bytes, rebuilt as u128);
                    drop(channel);
                    assert_eq!(transcript.finalize(), expected);
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "outer Merkle codeword changed before opening")]
    fn cap_checks_reconstructed_subtree_root() {
        let mut transcript = Transcript::new(StdChallenger::default());
        let budget = ((2usize << MIN_CAP_DEPTH) - 1) * size_of::<Digest>();
        let mut channel = OuterMerkle::with_cache(&mut transcript, true, budget, false);
        let mut values = vec![F::new(9); 1 << (MIN_CAP_DEPTH + 2)];
        let original = FieldBuffer::<P, _>::from_values(&values);
        let handle = channel.send_merkle_commitment(original.as_view(), 1);
        assert!(matches!(&handle, Handle::Cap { .. }));
        // Changing even a sibling of the queried leaf invalidates this block.
        values[3] = F::new(7);
        let changed = FieldBuffer::<P, _>::from_values(&values);
        channel.send_openings(&handle, changed.as_view(), &[Word(2)]);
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
