//! During capture each BLAKE2s invocation has one 32-bit lane per word.
//! Outside capture the original two-lane circuit is used unchanged.
use binius_frontend::{CircuitBuilder, Wire};

use crate::{
    dispatch,
    hashes::{Digest, authenticate_leaf},
    raw_hash_batch,
};

pub(crate) fn blake2s_pair_suffix(
    builder: &mut CircuitBuilder,
    state: &Digest,
    processed: u64,
    pending: &[Wire],
    suffixes: [&[Wire]; 2],
) -> [Digest; 2] {
    if !dispatch::active() {
        return raw_hash_batch::blake2s_pair_suffix(builder, state, processed, pending, suffixes);
    }
    assert!(pending.len() <= 64);
    assert_eq!(suffixes[0].len(), suffixes[1].len());
    // The prefix may end with a whole uncompressed block. Finalize exactly
    // once, even when both the pending buffer and the suffix are empty.
    let zero = builder.add_constant_64(0);
    let final_flag = builder.add_constant_64(u32::MAX.into());
    suffixes.map(|suffix| {
        let mut hash = *state;
        let bytes = [pending, suffix].concat();
        let blocks = bytes.len().div_ceil(64).max(1);
        for index in 0..blocks {
            let offset = index * 64;
            let block = std::array::from_fn(|word| {
                let start = offset + 4 * word;
                let byte = |i| bytes.get(start + i).copied().unwrap_or(zero);
                builder.bxor_multi(&[
                    byte(0),
                    builder.shl(byte(1), 8),
                    builder.shl(byte(2), 16),
                    builder.shl(byte(3), 24),
                ])
            });
            let count = processed
                .checked_add((offset + 64).min(bytes.len()) as u64)
                .expect("BLAKE2s byte counter overflow");
            let lo = builder.add_constant_64(count & u64::from(u32::MAX));
            let hi = builder.add_constant_64(count >> 32);
            let last = if index + 1 == blocks {
                final_flag
            } else {
                zero
            };
            hash = dispatch::compress(builder, &hash, &block, lo, hi, last);
        }
        hash
    })
}

pub(crate) fn authenticate_two_leaves(
    builder: &mut CircuitBuilder,
    leaves: [Digest; 2],
    indices: [Wire; 2],
    siblings: [&[[Wire; 4]]; 2],
    roots: [&Digest; 2],
) {
    if !dispatch::active() {
        return raw_hash_batch::authenticate_two_leaves(builder, leaves, indices, siblings, roots);
    }
    assert_eq!(siblings[0].len(), siblings[1].len());
    for lane in 0..2 {
        authenticate_leaf(
            builder,
            leaves[lane],
            indices[lane],
            siblings[lane],
            roots[lane],
        );
    }
}
