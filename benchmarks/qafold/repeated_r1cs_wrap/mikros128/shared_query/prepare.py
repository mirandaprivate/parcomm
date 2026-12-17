"""Prepare an optional hidden-query v12 variant in an isolated v11 build tree."""
import argparse
import ast
from pathlib import Path

HERE = Path(__file__).resolve().parent
WRAP = Path("benchmarks/qafold/repeated_r1cs_wrap")


def prepare(tree):
    root = tree.resolve(strict=True)
    w = root / WRAP
    if (root / ".git").exists() or w.resolve() in HERE.parents or not (w / "src/windowed.rs").is_file():
        raise ValueError("expected a prepared v11 tree")
    files = {}

    def edit(rel, before, after, count=1):
        f = w / rel
        if not f.is_file() or f.resolve() != f:
            raise ValueError(f"bad input path {f}")
        s = files.setdefault(f, f.read_text())
        if s.count(before) != count:
            raise ValueError(f"source changed at {f}: {before[:50]}")
        files[f] = s.replace(before, after)

    edit("Cargo.toml", "outer-karatsuba = [", 'outer-shared-query = ["outer-karatsuba", "opening-gadgets/shared-query"]\nouter-karatsuba = [')
    edit("opening_gadgets/Cargo.toml", "one-hot-areas = []",
         'one-hot-areas = []\nshared-query = ["packed-control-v8", "one-hot-areas"]')
    edit("opening_gadgets/lib.rs", "pub mod hidden_layout;",
         'pub mod hidden_layout;\npub const SHARED_QUERY: bool = cfg!(feature = "shared-query");')
    edit("src/outer.rs", "use anyhow::", '''const _: () = assert!(
    cfg!(feature = "outer-shared-query") == opening_gadgets::SHARED_QUERY
);
use anyhow::''')
    edit("src/outer.rs", 'if cfg!(feature = "outer-karatsuba") {\n    ("parcomm-single-packed-v11"',
         '''if cfg!(feature = "outer-shared-query") {
    ("parcomm-single-packed-v12", b"PCB3V012", b"ParComm/Binary/collection-v4/single-packed/v12")
} else if cfg!(feature = "outer-karatsuba") {
    ("parcomm-single-packed-v11"''')
    edit("src/outer.rs", "            // Hash and sum lanes, dot length, radix bits, IMUL counts, group width and one-hot areas.",
         "            // v11 arithmetic and, optionally, the v12 shared prefix table and two dot blocks.")
    edit("src/outer.rs", "43, 9, 11, 4, 1]);",
         '43, 9, 11, 4, 1]);\n            if cfg!(feature = "outer-shared-query") { h.update([1u8, 2]); }')
    edit("run_outer.py", "V11_PARAMS = [43, 9, 11, 4, 1]", '''V11_PARAMS = [43, 9, 11, 4, 1]
BACKENDS[12] = "parcomm-single-packed-v12"
V12_PARAMS = [*V11_PARAMS, 1, 2]''')
    edit("run_outer.py", "10, 11)", "10, 11, 12)", 5)
    edit("run_outer.py", "arithmetic = V11_PARAMS if version == 11 else V7_PARAMS",
         "arithmetic = {10: V7_PARAMS, 11: V11_PARAMS, 12: V12_PARAMS}[version]")
    ast.parse(files[w / "run_outer.py"])

    path = "opening_gadgets/hidden_query.rs"
    # Keep a reference for feature-gated differential tests.
    reference = w / "opening_gadgets/unshared_query.rs"
    files[reference] = (w / path).read_text()
    files[w / "opening_gadgets/lib.rs"] += (
        '\n#[cfg(feature = "test-projections")]\npub mod unshared_query;\n')
    edit("src/lib.rs", "mod additive_fri;", 'mod additive_fri;\n#[cfg(all(test, feature = "outer-shared-query"))]\nmod query_tests;\n#[cfg(all(test, feature = "outer-shared-query"))]\nmod bridge_tests;')
    files[w / "src/query_tests.rs"] = (HERE / "query_tests.rs").read_text()
    files[w / "src/bridge_tests.rs"] = (HERE / "bridge_tests.rs").read_text()
    edit(path, "const WINDOW: usize = 4;", '''const WINDOW: usize = 4;
#[cfg(feature = "shared-query")]
#[path = "shared_prefix.rs"]
mod shared_prefix;''')
    edit(path, "    let mut claim = ext.zero();", '''    #[cfg(feature = "shared-query")]
    let table = SHARE.then(|| tensor.table(&z, claims[0].col.len()));
    let mut claim = ext.zero();''')
    edit(path, "            let col_valid = tensor.valid_lengths(&col_z, cols, tiles[3].physical_cols);",
         '''            #[cfg(not(feature = "shared-query"))]
            let col_valid = tensor.valid_lengths(&col_z, cols, tiles[3].physical_cols);
            #[cfg(feature = "shared-query")]
            let (table, col_valid, mut main, mut mask) = {
                let t = table.as_ref().unwrap();
                assert_eq!(dim+1, t.unshifted.len());
                let valid = tensor.valid_with_products(&col_z, cols, tiles[3].physical_cols, &t.unshifted);
                (t, valid, Vec::with_capacity(16), Vec::with_capacity(16))
            };''')
    edit(path, "                let row_valid = tensor.valid_lengths(&row_z, rows, tiles[12].physical_rows);",
         '''                #[cfg(not(feature = "shared-query"))]
                let row_valid = tensor.valid_lengths(&row_z, rows, tiles[12].physical_rows);
                #[cfg(feature = "shared-query")]
                let row_valid = tensor.valid_with_products(&row_z, rows, tiles[12].physical_rows,
                    &tensor.select_prefixes(table, cols[j]));''')
    edit(path, '''                    total = f.ext_add(&total, &ext.mul(&projection, &start));
                    pad = f.ext_sub(&pad, &ext.mul(&valid, &pad_start));
                }
            }
            continue;''', '''                    #[cfg(not(feature = "shared-query"))]
                    {
                        total = f.ext_add(&total, &ext.mul(&projection, &start));
                        pad = f.ext_sub(&pad, &ext.mul(&valid, &pad_start));
                    }
                    #[cfg(feature = "shared-query")]
                    {
                        main.push((projection, start));
                        mask.push((valid, pad_start));
                    }
                }
            }
            #[cfg(feature = "shared-query")]
            {
                let dot = |terms: Vec<_>| {
                    let (x, y): (Vec<_>, Vec<_>) = terms.into_iter().unzip();
                    assert_eq!(x.len(), crate::dispatch::DOT_TERMS);
                    if crate::dispatch::dots_enabled() {
                        crate::dispatch::ext_dot_block(builder, &x, &y, field.modulus, field.degree, field.nonresidue)
                    } else {
                        f.ext_dot(&x, &y, field.degree, field.nonresidue)
                    }
                };
                total = f.ext_add(&total, &dot(main));
                pad = f.ext_sub(&pad, &dot(mask));
            }
            continue;''')
    edit(path, "    fn valid_lengths(", '    #[cfg(not(feature = "shared-query"))]\n    fn valid_lengths(')
    edit(path, "        let products = self.products(z);", """        self.valid_with_products(z, widths, last_physical, &self.products(z))
    }

    fn valid_with_products(
        &self, z: &[Extension], widths: [Wire; 4], last_physical: Wire, products: &[Extension],
    ) -> [Extension; 4] {
        assert_eq!(products.len(), z.len()+1);""")
    dst = w / "opening_gadgets/shared_prefix.rs"
    if dst.exists():
        raise ValueError("already prepared")
    files[dst] = (HERE / "shared_prefix.rs").read_text()
    for f in files:
        if f.resolve() != f or not f.is_relative_to(root):
            raise ValueError(f"unexpected output path {f}")
    for f, text in files.items():
        f.write_text(text, encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    prepare(parser.parse_args().tree)
