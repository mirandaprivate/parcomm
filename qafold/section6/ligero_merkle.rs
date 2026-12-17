//! Direct Ligero row commitments for the Section 6 auxiliary matrices.
//! Match QAFold's packed base-row format and the binary verifier's sampler.

use crate::{
    Result, check,
    field::{F, Scalar},
};
use mikros_qafold::{Digest, ProtocolHash};
use rayon::prelude::*;
use std::collections::BTreeMap;

type Hash = [u8; 32];

fn frame(hash: &mut ProtocolHash, label: &[u8], bytes: &[u8]) {
    hash.update((label.len() as u64).to_le_bytes());
    hash.update(label);
    hash.update((bytes.len() as u64).to_le_bytes());
    hash.update(bytes);
}

// Each column contributes one 16-byte extension-field symbol. The width
// counts symbols, even though the circuit receives their individual limbs.
fn leaf(row: impl ExactSizeIterator<Item = F>) -> Hash {
    let mut hash = ProtocolHash::new();
    frame(&mut hash, b"domain", b"qafold-short/base-row/v1");
    frame(&mut hash, b"width", &(row.len() as u64).to_le_bytes());
    for symbol in row {
        hash.update(Scalar::from(symbol).0);
    }
    hash.finalize().into()
}

fn parent(left: &Hash, right: &Hash) -> Hash {
    let mut hash = ProtocolHash::new();
    frame(&mut hash, b"domain", b"qafold-short/merkle-inner/v1");
    hash.update(left);
    hash.update(right);
    hash.finalize().into()
}

pub(super) struct Tree {
    levels: Vec<Vec<Hash>>,
}

impl Tree {
    pub(super) fn new(encoded_columns: &[Vec<F>]) -> Result<Self> {
        let n = encoded_columns.first().map_or(0, Vec::len);
        check(
            n.is_power_of_two() && encoded_columns.iter().all(|column| column.len() == n),
            "invalid Ligero codeword dimensions",
        )?;
        let leaves: Vec<_> = (0..n)
            .into_par_iter()
            .with_min_len(32)
            .map(|index| leaf(encoded_columns.iter().map(|column| column[index])))
            .collect();
        let mut levels = vec![leaves];
        for layer in 0..n.ilog2() as usize {
            let parents = levels[layer]
                .par_chunks_exact(2)
                .with_min_len(256)
                .map(|pair| parent(&pair[0], &pair[1]))
                .collect();
            levels.push(parents);
        }
        Ok(Self { levels })
    }

    pub(super) fn root(&self) -> Hash {
        self.levels.last().unwrap()[0]
    }

    pub(super) fn path(&self, index: usize) -> Vec<Hash> {
        self.levels[..self.levels.len() - 1]
            .iter()
            .enumerate()
            .map(|(layer, nodes)| nodes[(index >> layer) ^ 1])
            .collect()
    }
}

pub(super) fn verify(root: Hash, mut index: usize, row: &[F], path: &[Hash]) -> bool {
    if row.is_empty() || path.len() >= usize::BITS as usize || index >> path.len() != 0 {
        return false;
    }
    let mut node = leaf(row.iter().copied());
    for sibling in path {
        node = if index & 1 == 0 {
            parent(&node, sibling)
        } else {
            parent(sibling, &node)
        };
        index >>= 1;
    }
    node == root
}

/// QAFold's truncated Fisher–Yates shuffle. Keep only the touched slots
/// and preserve draw order, as required by the circuit's reverse swaps.
pub(super) fn sample(seed: Hash, queries: usize, n: usize) -> Vec<usize> {
    assert!(queries > 0 && queries <= n);
    if queries == n {
        return (0..n).collect();
    }
    let mut slots = BTreeMap::new();
    let mut result = Vec::with_capacity(queries);
    let mut counter = 0u64;
    for offset in 0..queries {
        let upper = (n - offset) as u128;
        let range = 1u128 << 64;
        let limit = range - range % upper;
        let slot = loop {
            let mut hash = ProtocolHash::new();
            hash.update(b"qafold-short-index/v1");
            hash.update(seed);
            hash.update(counter.to_le_bytes());
            counter = counter.checked_add(1).expect("Ligero sampler overflow");
            let bytes = hash.finalize();
            let draw = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as u128;
            if draw < limit {
                break (draw % upper) as usize;
            }
        };
        let tail = n - offset - 1;
        result.push(*slots.get(&slot).unwrap_or(&slot));
        let replacement = slots.remove(&tail).unwrap_or(tail);
        if slot != tail {
            slots.insert(slot, replacement);
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::{ShortBaseField, ShortFieldElement};

    #[test]
    fn packed_base_rows_and_paths_bind_positions_and_symbols() -> Result<()> {
        let columns: Vec<Vec<F>> = (0..3)
            .map(|col| (0..8).map(|i| F::from_u64(256 * col + i)).collect())
            .collect();
        let tree = Tree::new(&columns)?;
        // Independent BLAKE3 fixture with 16 little-endian bytes per symbol.
        assert_eq!(
            tree.root(),
            [
                128, 249, 203, 127, 181, 81, 63, 11, 214, 244, 76, 254, 126, 3, 62, 164, 15, 97,
                14, 144, 222, 190, 141, 43, 203, 78, 102, 224, 100, 209, 39, 58,
            ]
        );
        for i in 0..8 {
            let mut row: Vec<_> = columns.iter().map(|column| column[i]).collect();
            let mut path = tree.path(i);
            assert_eq!(path.len(), 3);
            assert!(verify(tree.root(), i, &row, &path));
            assert!(!verify(tree.root(), i ^ 1, &row, &path));
            assert!(!verify(tree.root(), i + 8, &row, &path));
            assert!(!verify(tree.root(), i, &row[..2], &path));
            path[2][1] ^= 1;
            assert!(!verify(tree.root(), i, &row, &path));
            row[0] += F::one();
            assert!(!verify(tree.root(), i, &row, &tree.path(i)));
        }
        Ok(())
    }

    #[test]
    fn singleton_and_invalid_shapes() -> Result<()> {
        let tree = Tree::new(&[vec![F::one()]])?;
        assert!(tree.path(0).is_empty());
        assert!(verify(tree.root(), 0, &[F::one()], &[]));
        assert!(!verify(tree.root(), 1, &[F::one()], &[]));
        assert!(Tree::new(&[]).is_err());
        assert!(Tree::new(&[vec![]]).is_err());
        assert!(Tree::new(&[vec![F::one(); 3]]).is_err());
        assert!(Tree::new(&[vec![F::one()], vec![F::one(); 2]]).is_err());
        Ok(())
    }

    #[test]
    fn sparse_shuffle_matches_materialized_draws() {
        let seed = [0x6a; 32];
        // Materialized Fisher–Yates draws for the binary sampler test seed.
        assert_eq!(
            sample(seed, 25, 32),
            [
                16, 11, 26, 22, 12, 1, 13, 17, 2, 6, 7, 10, 5, 24, 19, 0, 27, 29, 8, 20, 9, 23, 15,
                25, 31,
            ]
        );
        assert_eq!(sample(seed, 4, 4), vec![0, 1, 2, 3]);
    }
}
