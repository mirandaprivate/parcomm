#!/usr/bin/env python3
"""Compile both versions of private v7 folding functions in a disposable test crate."""
from pathlib import Path
import sys

before, tree = (Path(arg) for arg in sys.argv[1:])
src = Path("binius/crates/iop-prover/src")
test = tree / "benchmarks/qafold/repeated_r1cs_wrap/tests/compare_folds.rs"
queries = (tree / src / "fri/query.rs").read_text()
# Bring the actual query handles into the same Rust module to inspect private fields.
def handle(name):
    left = queries.index("pub struct " + name + "<")
    return queries[left:queries.index("impl<F, P, C, Data> ProxTestOracleProver", left)]

with test.open("x") as out:
    out.write("""#![allow(dead_code, unused_imports)]
use binius_field::{Ghash128b as G, PackedGhash4x128b as P, Field};
use binius_math::FieldBuffer;
""")
    for label, root in (("old", before), ("new", tree)):
        fri = (root / src / "fri/fold.rs").read_text()
        left = fri.index("pub struct ProxTestFolder")
        out.write("mod " + label + "_fri {\n")
        out.write("""use super::{P, G};
use std::{iter, ops::Deref};
use binius_field::{Field, PackedField};
use binius_math::{FieldBuffer, inner_product::inner_product_buffers,
    multilinear::eq::eq_ind_partial_eval};
use binius_utils::{checked_arithmetics::log2_ceil_usize, rayon::prelude::*};
""")
        out.write(handle("BrakedownOracleProver") + handle("BatchBrakedownOracleProver"))
        out.write(fri[left:fri.index("#[cfg(test)]", left)])
        out.write("""
pub(super) fn probe(words: &[FieldBuffer<P>], sizes: &[(usize,usize,usize)],
                    log: usize, challenges: &[G]) -> FieldBuffer<G> {
    let folders = words.iter().zip(sizes).enumerate().map(|(index,(word,&(early,later,lift)))|
        ProxTestFolder { log_early_batch_size:early, log_later_batch_size:later,
            log_lift:lift, codeword:word.as_view(), commitment:index }).collect();
    let (values, queries) = BatchBrakedownFolder::new(folders, log).fold(challenges);
    assert_eq!(queries.oracles.len(), words.len());
    for (i,h) in queries.oracles.iter().enumerate() {
        assert_eq!(h.commitment, i);
        assert_eq!(h.log_lift, sizes[i].2);
        assert_eq!(h.codeword.as_ref().as_ptr(), words[i].as_ref().as_ptr());
    }
    values
}
}
""")
        out.write("mod " + label + "_index {\n")
        out.write((root / src / "basefold/index_rounds.rs").read_text())
        out.write("""
pub(super) fn probe(logs: &[usize], gap: usize, seed: usize) -> Vec<super::G> {
    use super::{G, P, word, elem};
    use binius_alloc::GlobalAllocator;
    let mut nodes: Vec<_> = logs.iter().enumerate().map(|(i,&log)| {
        Some(IndexNode::<P,GlobalAllocator>{
            message:word(log, seed + 2*i), transparent:word(log, seed + 2*i+1), log_w:log+gap})
    }).collect();
    nodes.resize_with(nodes.len().next_power_of_two(), || None);
    let mut trace = vec![];
    let (node, claim) = bind_oracle_index_variables(nodes, elem(seed), |poly| {
        trace.extend_from_slice(&poly.0);
        elem(seed + trace.len())
    });
    trace.push(claim);
    trace.extend(node.message.iter_scalars());
    trace.extend(node.transparent.iter_scalars());
    trace
}
}
""")
    out.write(Path(__file__).with_name("fold_tests.rs").read_text())

