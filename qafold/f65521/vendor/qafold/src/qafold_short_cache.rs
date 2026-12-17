//! Bounded native cap for the original, row-oriented Merkle tree.
//! This is prover state only. Neither leaf framing nor proof layout changes.
use super::*;

// Fail over to streamed recomputation before a very small cap could turn an
// opening into a dense codeword gather. The cache budget concerns digests;
// these limits separately bound the extra rows used to rebuild subtrees.
const MAX_GROUP_ROWS: usize = 256;
const MAX_GATHER_BYTES: usize = 64 << 20;

impl ShortQaStreamedCache {
    /// Keep complete levels, from the root down. A zero result tells the
    /// caller to drop the entire cache, including its metadata.
    pub(crate) fn retain_tree_bytes(&mut self, limit: usize) -> usize {
        let levels = &mut self.tree.levels;
        let mut retained = 0;
        let mut first = levels.len();
        for level in levels.iter_mut().rev() {
            let bytes = level.len() * DIGEST_BYTES;
            if bytes > limit - retained {
                break;
            }
            // Vec::resize can reserve four slots for the one- and two-node levels.
            if level.capacity() > level.len() {
                level.shrink_to_fit();
            }
            retained += bytes;
            first -= 1;
        }
        if retained > 0 {
            levels.drain(..first);
        }
        retained
    }

    /// Gather each touched subtree once, even if several queries share it.
    /// The transcript order is restored when emitting the paths.
    pub(super) fn cached_queries<B: ShortBaseField, R>(
        &self,
        code: &ShortQaCode<B>,
        active_columns: usize,
        indices: &[usize],
        row_block: &R,
    ) -> Result<Option<Vec<ShortQaBaseRowQuery<B>>>, Error>
    where
        R: Fn(usize, usize, &mut [B]) -> Result<(), Error> + Sync,
    {
        let width = self.rows / self.tree.levels[0].len();
        if width > MAX_GROUP_ROWS {
            return Ok(None);
        }
        if active_columns > self.columns || indices.iter().any(|&row| row >= self.rows) {
            return Err(Error::EncodingError);
        }
        let mut groups: Vec<_> = indices.iter().map(|row| row / width).collect();
        groups.sort_unstable();
        groups.dedup();
        let stride = width
            .checked_mul(self.columns)
            .ok_or(Error::EncodingError)?;
        let len = groups
            .len()
            .checked_mul(stride)
            .ok_or(Error::EncodingError)?;
        if width > 1 && len.saturating_mul(core::mem::size_of::<B>()) > MAX_GATHER_BYTES {
            return Ok(None);
        }
        let mut samples = vec![B::zero(); len];
        let batch = work_columns::<B>(self.rows, self.columns)?;
        let mut encoded = zeroed_field_vec::<B>(self.rows * batch);
        for first in (0..active_columns).step_by(batch) {
            let cols = batch.min(self.columns - first);
            let message = &mut encoded[..code.message_len() * cols];
            row_block(first, cols, message)?;
            if crate::qafold_short::is_zero_slice(message) {
                continue;
            }
            // The mixed tail uses the very same linear compaction as commit.
            // Unvisited cells of the gathered full-width rows stay zero.
            let used = compact_zero_suffix(message, cols);
            code.encode_base_rows(&mut encoded[..self.rows * used], used)?;
            for (&group, rows) in groups.iter().zip(samples.chunks_exact_mut(stride)) {
                let start = group * width * used;
                let source = &encoded[start..start + width * used];
                for (dst, src) in rows
                    .chunks_exact_mut(self.columns)
                    .zip(source.chunks_exact(used))
                {
                    dst[first..first + used].copy_from_slice(src);
                }
            }
        }
        drop(encoded);
        self.authenticate_samples(&groups, width, &samples, indices)
            .map(Some)
    }

    fn authenticate_samples<B: ShortBaseField>(
        &self,
        groups: &[usize],
        width: usize,
        samples: &[B],
        indices: &[usize],
    ) -> Result<Vec<ShortQaBaseRowQuery<B>>, Error> {
        let stride = width * self.columns;
        let rebuild = |(slot, &group): (usize, &usize)| {
            let rows = &samples[slot * stride..(slot + 1) * stride];
            let leaves = hash_encoded_rows_ordered::<B, _, true>(
                rows,
                width,
                self.columns,
                B::CANONICAL_BYTES,
                LEAF_BASE_DOMAIN,
                |value, bytes| value.write_canonical_bytes(bytes),
                Vec::new(),
            )?;
            let subtree = Blake3MerkleTree::from_leaves(leaves)?;
            if subtree.root() != self.tree.levels[0][group] {
                return Err(Error::InvalidCommitment);
            }
            Ok(subtree)
        };
        let subtrees = if width == 1 {
            Vec::new()
        } else {
            #[cfg(feature = "parallel")]
            let iter = groups.par_iter();
            #[cfg(not(feature = "parallel"))]
            let iter = groups.iter();
            iter.enumerate()
                .map(rebuild)
                .collect::<Result<Vec<_>, Error>>()?
        };
        indices
            .iter()
            .map(|&index| {
                let group = index / width;
                let offset = index % width;
                let slot = groups
                    .binary_search(&group)
                    .map_err(|_| Error::InvalidCommitment)?;
                let start = slot * stride + offset * self.columns;
                let row = samples[start..start + self.columns].to_vec();
                let upper = self.tree.path(group)?;
                let path = if width > 1 {
                    let mut lower = subtrees[slot].path(offset)?;
                    lower.siblings.extend(upper.siblings);
                    lower
                } else {
                    upper
                };
                Ok(ShortQaBaseRowQuery { row, path })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FullPrime65521Ext8 as F;

    #[test]
    fn bounded_cache_recovers_sampled_rows_without_reading_padded_batches() {
        let rows = 512;
        let columns = 32;
        let code = ShortQaCode::<F>::sample_systematic(rows / 2, 2, [19; 32]).unwrap();
        let fill = |first: usize, width: usize, out: &mut [F]| {
            // Two nonzero columns in the second batch. Later batches must be
            // skipped, but their zero cells are still part of every leaf.
            assert!(first < 10);
            for (row, dst) in out.chunks_exact_mut(width).enumerate() {
                for (col, value) in dst.iter_mut().enumerate() {
                    *value = if first + col < 10 {
                        F::from_u64((101 * row + first + col + 1) as u64)
                    } else {
                        F::zero()
                    };
                }
            }
            Ok(())
        };
        let mut full = vec![F::zero(); rows * columns];
        fill(0, columns, &mut full[..rows / 2 * columns]).unwrap();
        code.encode_base_rows(&mut full, columns).unwrap();
        let leaves = full
            .chunks_exact(columns)
            .map(|row| hash_base_row(row).unwrap())
            .collect();
        let tree = Blake3MerkleTree::from_leaves(leaves).unwrap();
        let indices = [5, 33, 511, 266, 284, 300];
        let mut cache = ShortQaStreamedCache {
            tree: tree.clone(),
            rows,
            columns,
            profile: [0; 32],
        };
        for budget in [usize::MAX, 2048, 1024] {
            assert!(cache.retain_tree_bytes(budget) <= budget);
            let actual = cache
                .cached_queries(&code, 10, &indices, &fill)
                .unwrap()
                .unwrap();
            for (&row, query) in indices.iter().zip(actual) {
                assert_eq!(query.path, tree.path(row).unwrap());
                assert_eq!(query.row, full[row * columns..(row + 1) * columns]);
            }
        }
        assert_eq!(cache.retain_tree_bytes(DIGEST_BYTES), DIGEST_BYTES);
        // One 512-row group exceeds the bound, so fall back before encoding.
        assert!(
            cache
                .cached_queries(&code, 10, &indices, &|_, _, _| {
                    panic!("unexpected encoding")
                })
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn cached_paths_match_full_tree_with_shared_groups_and_unsorted_queries() {
        let rows = 128;
        let columns = 5;
        let values: Vec<_> = (0..rows * columns)
            .map(|i| F::from_u64(3 + i as u64))
            .collect();
        let leaves = values
            .chunks_exact(columns)
            .map(|row| hash_base_row(row).unwrap())
            .collect();
        let full = Blake3MerkleTree::from_leaves(leaves).unwrap();
        let indices = [127, 1, 0, 93, 92, 11, 10];
        for width in [1, 2, 4, 16, 32, 128] {
            let mut cache = ShortQaStreamedCache {
                tree: full.clone(),
                rows,
                columns,
                profile: [0; 32],
            };
            let cap = (2 * (rows / width) - 1) * DIGEST_BYTES;
            assert_eq!(cache.retain_tree_bytes(cap + 1), cap);
            assert_eq!(cache.tree.root(), full.root());
            let mut groups: Vec<_> = indices.iter().map(|i| i / width).collect();
            groups.sort_unstable();
            groups.dedup();
            let stride = width * columns;
            let mut gathered: Vec<F> = groups
                .iter()
                .flat_map(|&i| values[i * stride..(i + 1) * stride].iter().copied())
                .collect();
            let actual = cache
                .authenticate_samples(&groups, width, &gathered, &indices)
                .unwrap();
            for (&row, q) in indices.iter().zip(actual) {
                assert_eq!(q.path, full.path(row).unwrap());
                assert_eq!(q.row, values[row * columns..(row + 1) * columns]);
            }
            if width > 1 {
                gathered[0] += F::one();
                assert!(
                    cache
                        .authenticate_samples(&groups, width, &gathered, &indices)
                        .is_err()
                );
            }
            assert_eq!(cache.retain_tree_bytes(DIGEST_BYTES - 1), 0);
        }
    }
}
