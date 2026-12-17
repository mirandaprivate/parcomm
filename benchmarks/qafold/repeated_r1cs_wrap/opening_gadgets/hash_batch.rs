//! Each lane is recorded independently, then paired by the outer M4 template.
use binius_frontend::{CircuitBuilder, Wire};
use crate::hashes::{Digest, authenticate_leaf};
pub(crate) fn authenticate_two_leaves(
    builder: &mut CircuitBuilder,
    leaves: [Digest; 2],
    indices: [Wire; 2],
    siblings: [&[[Wire; 4]]; 2],
    roots: [&Digest; 2],
) {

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
