#!/usr/bin/env python3
"""Add the optional v13 range table to a disposable v12-capable build."""
import argparse
import ast
from pathlib import Path

HERE = Path(__file__).resolve().parent
WRAP = Path("benchmarks/qafold/repeated_r1cs_wrap")


def prepare(tree):
    root = tree.resolve(strict=True)
    w = root / WRAP
    if ((root / ".git").exists() or w.resolve() in HERE.parents
            or not (root / "b3-v7-source.sha256").is_file()
            or not (w / "src/query_tests.rs").is_file()):
        raise ValueError("expected a prepared v12 tree")
    files = {}

    def edit(rel, old, new, count=1):
        path = w / rel
        if not path.is_file() or path.resolve() != path:
            raise ValueError(f"unexpected source: {path}")
        s = files.setdefault(path, path.read_text(encoding="utf8"))
        if s.count(old) != count:
            raise ValueError(f"source changed: {path} at {old[:50]}")
        files[path] = s.replace(old, new)

    edit("Cargo.toml", "outer-karatsuba = [",
         'outer-range-table = ["outer-karatsuba", "opening-gadgets/range-table"]\nouter-karatsuba = [')
    edit("opening_gadgets/Cargo.toml", "one-hot-areas = []",
         'one-hot-areas = []\nrange-table = ["one-hot-areas"]')
    edit("src/outer.rs", 'if cfg!(feature = "outer-shared-query") {\n    ("parcomm-single-packed-v12"',
         '''if cfg!(feature = "outer-range-table") {
    ("parcomm-single-packed-v13", b"PCB3V013", b"ParComm/Binary/collection-v4/single-packed/v13")
} else if cfg!(feature = "outer-shared-query") {
    ("parcomm-single-packed-v12"''')
    edit("src/outer.rs", 'use anyhow::', '''#[cfg(all(feature = "outer-range-table", feature = "outer-shared-query"))]
compile_error!("v12 and v13 have distinct circuit schedules");
use anyhow::''')
    edit("src/outer.rs", 'if cfg!(feature = "outer-shared-query") { h.update([1u8, 2]); }',
         '''if cfg!(feature = "outer-shared-query") { h.update([1u8, 2]); }
            if cfg!(feature = "outer-range-table") { h.update([64u8, 16, 32, 1]); }''')
    edit("run_outer.py", "V12_PARAMS = [*V11_PARAMS, 1, 2]", '''V12_PARAMS = [*V11_PARAMS, 1, 2]
BACKENDS[13] = "parcomm-single-packed-v13"
V13_PARAMS = [*V11_PARAMS, 64, 16, 32, 1]''')
    edit("run_outer.py", "10, 11, 12)", "10, 11, 12, 13)", 5)
    edit("run_outer.py", "12: V12_PARAMS}[version]", "12: V12_PARAMS, 13: V13_PARAMS}[version]")
    ast.parse(files[w / "run_outer.py"])

    base = w.parent / "binary_wrap/src/karatsuba.rs"
    edit(base, "        let d = output.len();", """        self.k_relation::<false>(left, right, nr, output);
    }

    /// Used only by the fused relation. All limbs, including outputs, must
    /// also be constrained by the shared range table on the same wires.
    #[cfg(feature = "range-table")]
    pub fn constrain_with_range_table(
        &self, left: &[Vec<Wire>], right: &[Vec<Wire>], nr: u64, output: &[Wire],
    ) {
        self.k_relation::<true>(left, right, nr, output);
    }

    fn k_relation<const SHARED: bool>(
        &self, left: &[Vec<Wire>], right: &[Vec<Wire>], nr: u64, output: &[Wire],
    ) {
        let d = output.len();""")
    edit(base, "            self.canonical_inputs(input);", "            if !SHARED { self.canonical_inputs(input); }")
    edit(base, "        self.canonical_inputs(output);", "        if !SHARED { self.canonical_inputs(output); }")
    edit("src/single.rs", "use super::{Operation, Run};", '''use super::{Operation, Run};
#[cfg(feature = "outer-range-table")]
#[path = "range_table.rs"]
mod range_table;''')
    edit("src/single.rs", '        let (cs, layout) = merge::compile(control.circuit.shared_constraints(), visible, &blocks)?;',
         '''        #[cfg(feature = "outer-range-table")]
        range_table::attach(control.circuit.constraint_system(), params, dots, &mut blocks, &mut operations)?;
        let (cs, layout) = merge::compile(control.circuit.shared_constraints(), visible, &blocks)?;''')
    for name in ["range_table.rs", "range_tests.rs"]:
        dst = w / "src" / name
        if dst.exists():
            raise ValueError(f"existing destination {dst}")
        files[dst] = (HERE / name).read_text(encoding="utf8")
    for path in files:
        if path.resolve() != path or not path.is_relative_to(root):
            raise ValueError(f"invalid output path: {path}")
    for path, s in files.items():
        path.write_text(s, encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    prepare(parser.parse_args().tree)
