#!/usr/bin/env python3
"""Add opt-in v11 to a disposable v10 tree prepared through intmul/prepare.py."""
import argparse
import ast
from pathlib import Path

HERE = Path(__file__).resolve().parent
REL = Path("benchmarks/qafold/repeated_r1cs_wrap")


def prepare(tree):
    root = tree.resolve(strict=True)
    wrap = root / REL
    field = wrap.parent / "binary_wrap/src/field.rs"
    dest = field.with_name("karatsuba.rs")
    if ((root / ".git").exists() or wrap.resolve() in HERE.parents
            or not (root / "b3-v7-source.sha256").is_file()
            or not (wrap / "src/implicit_compile.rs").is_file()
            or dest.exists()):
        raise ValueError("expected a fresh disposable v10 tree")
    files = {}

    def edit(path, old, new, count=1):
        path = wrap / path
        if not path.is_file() or path.resolve() != path:
            raise ValueError(f"unexpected source path {path}")
        text = files.setdefault(path, path.read_text())
        if text.count(old) != count:
            raise ValueError(f"unexpected source in {path}: {old!r}")
        files[path] = text.replace(old, new)

    edit("Cargo.toml", 'outer-single-packed = ["outer-packed-sums"]',
         'outer-single-packed = ["outer-packed-sums"]\nouter-karatsuba = ["outer-single-packed", "opening-gadgets/one-hot-areas"]')
    # Keep the older binary and patches on their original domain context.
    edit("src/additive_fri.rs",
         "use binius_math::ntt::{NeighborsLastMultiThread, domain_context::GaoMateerOnTheFly};",
         """use binius_math::ntt::NeighborsLastMultiThread;
#[cfg(feature = "outer-karatsuba")]
#[path = "windowed.rs"]
mod windowed;
#[cfg(feature = "outer-karatsuba")]
type ProverDomain = windowed::WindowedDomain;
#[cfg(not(feature = "outer-karatsuba"))]
type ProverDomain = binius_math::ntt::domain_context::GaoMateerOnTheFly<F>;""")
    edit("src/additive_fri.rs", "NeighborsLastMultiThread<GaoMateerOnTheFly<F>>",
         "NeighborsLastMultiThread<ProverDomain>")
    edit("src/additive_fri.rs", "GaoMateerOnTheFly::generate(", "ProverDomain::generate(")
    files[wrap / "src/windowed.rs"] = (HERE / "windowed.rs").read_text()
    edit("opening_gadgets/hidden_layout.rs", "const INTERVALS: usize = 4;",
         """const INTERVALS: usize = 4;
pub const BINARY_AREAS: bool = cfg!(feature = "one-hot-areas");""")
    edit("src/outer.rs", "use anyhow::", """const _: () = assert!(
    cfg!(feature = "outer-karatsuba") == opening_gadgets::hidden_layout::BINARY_AREAS
);

use anyhow::""")
    edit("opening_gadgets/Cargo.toml", "packed-control-v8 = []",
         "packed-control-v8 = []\none-hot-areas = []")
    edit("opening_gadgets/hidden_layout.rs", "                let area = builder.imul(row.size, col.size).1;",
         """                // intervals() returns zero or a power of two. The
                // product of two such monomials has degree <=60, so
                // carryless multiplication is exact, without reduction.
                // The raw, unrounded dimensions above still require IMUL.
                #[cfg(feature = "one-hot-areas")]
                let area = builder.bmul(row.size, zero, col.size, zero).0;
                #[cfg(not(feature = "one-hot-areas"))]
                let area = builder.imul(row.size, col.size).1;""")
    edit(field, 'use binius_core::Word;',
         '#[path = "karatsuba.rs"]\nmod karatsuba;\n\nuse binius_core::Word;')
    files[dest] = (HERE / "karatsuba.rs").read_text()
    edit(field, "    fn check_dot_quotient(&self, value: Wire, q: Wire, residue: Wire) {",
         """    fn check_dot_quotient(&self, value: Wire, q: Wire, residue: Wire) {
        self.checked_quotient::<false>(value, q, residue)
    }

    fn checked_quotient<const ALREADY_CANONICAL: bool>(&self, value: Wire, q: Wire, residue: Wire) {""")
    edit(field, "        self.constrain(residue);\n        // p = 2^width",
         "        if !ALREADY_CANONICAL { self.constrain(residue); }\n        // p = 2^width")
    # Only the direct, unprojected v11 product uses the new canonicality checks.
    edit("src/collection.rs", '''        for &wire in inputs {
            field.constrain(wire);
        }
        let (x, y):''', '''        let karatsuba = grouped && !projected && cfg!(feature = "outer-karatsuba");
        if !karatsuba {
            for &wire in inputs {
                field.constrain(wire);
            }
        }
        let (x, y):''')
    edit("src/collection.rs", "        if grouped {\n            field.constrain_ext_dot_grouped",
         """        if karatsuba {
            field.constrain_karatsuba(&x, &y, nr, output);
        } else if grouped {
            field.constrain_ext_dot_grouped""")
    # Wire and domain separation are both mandatory for a changed circuit.
    edit("src/outer.rs", 'if cfg!(feature = "outer-single-packed") {\n    ("parcomm-single-packed-v10"',
         '''if cfg!(feature = "outer-karatsuba") {
    ("parcomm-single-packed-v11", b"PCB3V011", b"ParComm/Binary/collection-v4/single-packed/v11")
} else if cfg!(feature = "outer-single-packed") {
    ("parcomm-single-packed-v10"''')
    edit("src/outer.rs", '        if cfg!(feature = "outer-single-packed") {\n            // BLAKE3',
         '''        if cfg!(feature = "outer-karatsuba") {
            // Hash and sum lanes, dot length, radix bits, IMUL counts, group width and one-hot areas.
            h.update([2u8, 64, opening_gadgets::dispatch::DOT_TERMS as u8, 43, 9, 11, 4, 1]);
        } else if cfg!(feature = "outer-single-packed") {
            // BLAKE3''')
    edit("src/single.rs", "        self.control.circuit.constraint_system().verify(&values)?;",
         '''        // Only omit the redundant control preflight. Proving, public
        // binding, self-verification and standalone verification still run.
        if cfg!(any(test, debug_assertions, not(feature = "outer-karatsuba")))
            || std::env::var_os("PARCOMM_CHECK_CONTROL").is_some()
        {
            self.control.circuit.constraint_system().verify(&values)?;
        }''')
    files[wrap / "src/single.rs"] += (
        '\n#[cfg(all(test, feature = "outer-karatsuba"))]\n'
        '#[path = "karatsuba_tests.rs"]\nmod karatsuba_tests;\n')
    files[wrap / "src/karatsuba_tests.rs"] = (HERE / "tests.rs").read_text()
    edit("run_outer.py", 'BACKENDS[10] = "parcomm-single-packed-v10"',
         'BACKENDS[10] = "parcomm-single-packed-v10"\nBACKENDS[11] = "parcomm-single-packed-v11"\nV11_PARAMS = [43, 9, 11, 4, 1]')
    edit("run_outer.py", "in (5, 7, 8, 9, 10)", "in (5, 7, 8, 9, 10, 11)")
    edit("run_outer.py", "version == 10", "version in (10, 11)", 3)
    edit("run_outer.py", 'getattr(args, "outer_version", None) == 10',
         'getattr(args, "outer_version", None) in (10, 11)')
    edit("run_outer.py", 'domain = b"ParComm/Binary/collection-v4/single-packed/v10"\n'
         '        params = bytes([2, 64, DOT_TERMS, *V7_PARAMS])',
         'domain = f"ParComm/Binary/collection-v4/single-packed/v{version}".encode()\n'
         '        arithmetic = V11_PARAMS if version == 11 else V7_PARAMS\n'
         '        params = bytes([2, 64, DOT_TERMS, *arithmetic])')
    ast.parse(files[wrap / "run_outer.py"])
    for path in files:
        if path.resolve() != path or not path.is_relative_to(root):
            raise ValueError(f"unexpected output path {path}")
    for path, text in files.items():
        path.write_text(text, encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    prepare(parser.parse_args().tree)
