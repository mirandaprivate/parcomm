#!/usr/bin/env python3
"""Add opt-in v14 offset folding to a disposable tree prepared through v13."""
import argparse
import ast
from pathlib import Path
from textwrap import dedent, indent

HERE = Path(__file__).resolve().parent
WRAP = Path("benchmarks/qafold/repeated_r1cs_wrap")


def prepare(tree):
    root = tree.resolve(strict=True)
    w = root / WRAP
    if ((root / ".git").exists() or w.resolve() in HERE.parents
            or not (root / "b3-v7-source.sha256").is_file()
            or not (w / "src/range_table.rs").is_file()):
        raise ValueError("expected a prepared v13 tree")
    files = {}

    def edit(rel, old, new, count=1):
        path = w / rel
        if not path.is_file() or path.resolve() != path:
            raise ValueError(f"unexpected source {path}")
        text = files.setdefault(path, path.read_text(encoding="utf8"))
        if text.count(old) != count:
            raise ValueError(f"source changed at {path}: {old[:50]}")
        files[path] = text.replace(old, new)

    edit("Cargo.toml", "outer-range-table = [",
         'outer-offset-suffix = ["outer-range-table", "opening-gadgets/offset-suffix"]\nouter-range-table = [')
    edit("opening_gadgets/Cargo.toml", 'range-table = ["one-hot-areas"]',
         'range-table = ["one-hot-areas"]\noffset-suffix = ["range-table", "packed-control-v8"]')
    edit("opening_gadgets/lib.rs", "pub mod hidden_layout;",
         'pub mod hidden_layout;\npub const OFFSET_SUFFIX: bool = cfg!(feature = "offset-suffix");')
    edit("src/outer.rs", "use anyhow::", '''const _: () = assert!(
    cfg!(feature = "outer-offset-suffix") == opening_gadgets::OFFSET_SUFFIX
);
use anyhow::''')
    edit("src/outer.rs", 'if cfg!(feature = "outer-range-table") {\n    ("parcomm-single-packed-v13"',
         '''if cfg!(feature = "outer-offset-suffix") {
    ("parcomm-single-packed-v14", b"PCB3V014", b"ParComm/Binary/collection-v4/single-packed/v14")
} else if cfg!(feature = "outer-range-table") {
    ("parcomm-single-packed-v13"''')
    edit("src/outer.rs", "h.update([64u8, 16, 32, 1]); }",
         '''h.update([64u8, 16, 32, 1]); }
            // Four-bit windows, eight strips of area per slot, predecessor selection.
            if cfg!(feature = "outer-offset-suffix") { h.update([4u8, 3, 1]); }''')
    edit("run_outer.py", "V13_PARAMS = [*V11_PARAMS, 64, 16, 32, 1]", '''V13_PARAMS = [*V11_PARAMS, 64, 16, 32, 1]
BACKENDS[14] = "parcomm-single-packed-v14"
V14_PARAMS = [*V13_PARAMS, 4, 3, 1]''')
    edit("run_outer.py", "10, 11, 12, 13)", "10, 11, 12, 13, 14)", 5)
    edit("run_outer.py", "13: V13_PARAMS}[version]", "13: V13_PARAMS, 14: V14_PARAMS}[version]")
    ast.parse(files[w / "run_outer.py"])

    # These are aliases to the already constrained layout wires. No extra witness.
    layout = "opening_gadgets/hidden_layout.rs"
    edit(layout, "    pub offset: Wire,", '''    pub offset: Wire,
    #[cfg(feature = "offset-suffix")]
    pub area: Wire,
    #[cfg(feature = "offset-suffix")]
    pub end: Wire,''')
    edit(layout, "                    offset: zero,", '''                    offset: zero,
                    #[cfg(feature = "offset-suffix")]
                    area,
                    #[cfg(feature = "offset-suffix")]
                    end: zero,''')
    edit(layout, '    buckets\n}', '''    #[cfg(feature = "offset-suffix")]
    for tile in &mut buckets {
        tile.end = cursor;
    }
    buckets
}''')

    path = "opening_gadgets/hidden_query.rs"
    edit(path, "const WINDOW: usize = 4;", '''const WINDOW: usize = 4;
#[cfg(feature = "offset-suffix")]
#[path = "offset_suffix.rs"]
mod offset_suffix;''')
    edit(path, "    let mut claim = ext.zero();", '''    #[cfg(feature = "offset-suffix")]
    let offsets = if SHARE {
        tensor.offset_plan(claims.len(), buckets[0].end, &fold, &z)
    } else {
        None
    };
    let mut claim = ext.zero();''')
    edit(path, '''                    let start = tensor.window_monomial(offset, fold_windows);
                    let pad_start = tensor.window_monomial(offset, pad_windows);''',
         '''                    let unfused = || [
                        tensor.window_monomial(offset, fold_windows),
                        tensor.window_monomial(offset, pad_windows),
                    ];
                    #[cfg(not(feature = "offset-suffix"))]
                    let [start, pad_start] = unfused();
                    #[cfg(feature = "offset-suffix")]
                    let [start, pad_start] = match &offsets {
                        Some(plan) => tensor.offset_pair(
                            plan, &tiles[4 * i + j], [fold_windows, pad_windows],
                        ),
                        None => unfused(),
                    };''')
    # Use exactly the original mux tree, with an entry point before unpacking.
    query = files[w / path]
    lo = query.index("                let mut choices = table.clone();")
    hi = query.index("                let chosen = choices.pop().unwrap();", lo)
    body = dedent(query[lo:hi]).replace("table.clone()", "table.to_vec()")
    edit(path, query[lo:hi] + "                let chosen = choices.pop().unwrap();",
         "                let chosen = self.window_choice(offset, window, table);")
    signature = "    fn window_monomial(&self, offset: Wire, tables: &[Vec<Control>]) -> Extension {"
    edit(path, signature, '''    fn window_choice(&self, offset: Wire, window: usize, table: &[Control]) -> Control {
''' + indent(body, "        ") + '''        choices.pop().unwrap()
    }

''' + signature)

    edit("src/lib.rs", "mod additive_fri;", '''mod additive_fri;
#[cfg(all(test, feature = "outer-offset-suffix"))]
mod offset_tests;''')
    for rel in ["opening_gadgets/offset_suffix.rs", "src/offset_tests.rs"]:
        dst = w / rel
        if dst.exists():
            raise ValueError(f"existing destination {dst}")
        files[dst] = (HERE / dst.name).read_text(encoding="utf8")

    # Use the identical terminal-query recorder from the preceding stage.
    recorder = (w / "src/query_tests.rs").read_text(encoding="utf8")
    start = recorder.index("fn count(")
    end = recorder.index("#[test]", start)
    files[w / "src/offset_tests.rs"] += "\n" + recorder[start:end]

    for path in files:
        if path.resolve() != path or not path.is_relative_to(root):
            raise ValueError(f"invalid output path {path}")
    for path, text in files.items():
        path.write_text(text, encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    prepare(parser.parse_args().tree)
