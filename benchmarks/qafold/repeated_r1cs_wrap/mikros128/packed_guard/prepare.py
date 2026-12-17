#!/usr/bin/env python3
"""Install the optional paired high-half guard on a disposable v15 tree.

The v16 frame and binding cover the changed constraint system.
"""
import argparse
import ast
from pathlib import Path
from textwrap import indent


HERE = Path(__file__).resolve().parent
WRAP = Path("benchmarks/qafold/repeated_r1cs_wrap")


def prepare(tree):
    root = tree.resolve(strict=True)
    w = root / WRAP
    if ((root / ".git").exists() or w.resolve() in HERE.parents
            or not (root / "b3-v7-source.sha256").is_file()
            or not (w / "opening_gadgets/offset_suffix.rs").is_file()):
        raise ValueError("expected a disposable tree prepared through v15")

    files = {}

    def edit(rel, old, new, count=1):
        path = w / rel
        if not path.is_file() or path.resolve() != path:
            raise ValueError(f"unexpected source {path}")
        text = files.setdefault(path, path.read_text(encoding="utf8"))
        if text.count(old) != count:
            raise ValueError(f"source changed at {path}: {old[:60]}")
        files[path] = text.replace(old, new)

    feature = 'outer-blake3 = ["outer-offset-suffix"]'
    manifest = (w / "Cargo.toml").read_text(encoding="utf8")
    if "outer-packed-guard =" in manifest:
        raise ValueError("paired guard already installed")
    edit("Cargo.toml", feature, feature + '\nouter-packed-guard = ["outer-blake3"]')
    path = "src/hash_paired.rs"
    signature = "    pub(super) fn hash_pair_template(count: usize, projected: bool) -> Result<Self> {"
    edit(path, signature, signature + '''
        Self::hash_guard_template(count, projected, !projected && cfg!(feature = "outer-packed-guard"))
    }

    fn hash_guard_template(count: usize, projected: bool, paired: bool) -> Result<Self> {
        ensure!(!paired || !projected, "paired guard only supports direct hash ports");''')

    old = '''        // Constrain both halves before packing. Otherwise a noncanonical
        // low word can cancel bits in the high word, or shifting the high
        // word can silently discard bits. Only the projection mask is free.
        for &word in &ports {
            builder.assert_zero("canonical u32", builder.shr(word, 32));
        }
'''
    edit(path, old, "        if !paired {\n" + indent(old, "    ") + "        }\n")
    call = "        let result = binius_circuits::blake3::blake3_compress_2x("
    edit(path, call, '''        if paired {
            // For p = x XOR (y << 32), p >> 32 = x_hi XOR y_lo.
            // Full-word equality with y forces y_hi = 0 and x_hi = 0.
            // Include the eight outputs: compression alone sees only p.
            for (&p, pair) in packed.iter().zip(ports.chunks_exact(2)) {
                builder.assert_eq("canonical u32 pair", builder.shr(p, 32), pair[1]);
            }
        }
''' + call)
    test = (HERE / "guard_tests.rs").read_text(encoding="utf8")
    anchor = "    #[test]\n    fn paired_hash_checks_both_lanes_and_canonical_words()"
    edit(path, anchor, indent(test.rstrip(), "    ") + "\n\n" + anchor)

    edit("src/outer.rs", 'if cfg!(feature = "outer-blake3") {\n    ("parcomm-single-packed-v15"',
         '''if cfg!(feature = "outer-packed-guard") {
    ("parcomm-single-packed-v16", b"PCB3V016", b"ParComm/Binary/collection-v4/single-packed/v16")
} else if cfg!(feature = "outer-blake3") {
    ("parcomm-single-packed-v15"''')
    edit("src/outer.rs", "h.update([3u8, 3, 32]); }",
         '''h.update([3u8, 3, 32]); }
            // One canonicality constraint for each pair of 32-bit ports.
            if cfg!(feature = "outer-packed-guard") { h.update([35u8, 2]); }''')
    edit("run_outer.py", "V15_PARAMS = [*V14_PARAMS, 3, 3, 32]",
         '''V15_PARAMS = [*V14_PARAMS, 3, 3, 32]
BACKENDS[16] = "parcomm-single-packed-v16"
V16_PARAMS = [*V15_PARAMS, 35, 2]''')
    edit("run_outer.py", "10, 11, 12, 13, 14, 15)", "10, 11, 12, 13, 14, 15, 16)", 5)
    edit("run_outer.py", "15: V15_PARAMS}[version]", "15: V15_PARAMS, 16: V16_PARAMS}[version]")
    edit("run_outer.py", "BLAKE3_BACKENDS = {BACKENDS[15]}",
         "BLAKE3_BACKENDS = {BACKENDS[15], BACKENDS[16]}")
    ast.parse(files[w / "run_outer.py"])

    for path, text in files.items():
        path.write_text(text, encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    prepare(parser.parse_args().tree)
