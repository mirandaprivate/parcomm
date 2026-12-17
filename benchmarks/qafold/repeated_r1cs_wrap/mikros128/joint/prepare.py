#!/usr/bin/env python3
"""Optimize a disposable, prepared stream_cap v16 tree without changing its wire format."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
WRAP = Path("benchmarks/qafold/repeated_r1cs_wrap")


def replace_range(source, start, stop, fragment):
    if source.count(start) != 1:
        raise ValueError(f"unexpected marker {start!r}")
    first = source.index(start)
    end = source.index(stop, first)
    return source[:first] + fragment + source[end:]


def pcs(tree):
    base = tree / "binius/crates/iop-prover/src/basefold"
    idx = base / "index_rounds.rs"
    channel = base / "channel.rs"
    for path, expected in (
        (idx, "f40e39eaaeb05996a9be443b35f04495f128e0698e7689b83a7c0e080f8eae5f"),
        (channel, "e81357518f1eef01ce9f1d5c9ecc364cc5f02f2aa78eb3acbec0b58496618e74"),
    ):
        if path != path.resolve() or sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"not the pinned stream_cap source: {path}")
    def part(name):
        return (HERE / "pcs" / (name + ".rs")).read_text(encoding="utf8")

    reference = tree / WRAP / "tests/support/reference_index.rs"
    reference.parent.mkdir(parents=True, exist_ok=True)
    with reference.open("xb") as dest:
        dest.write(idx.read_bytes())
    code = idx.read_text(encoding="utf8")
    code = code.replace("use binius_field::{Field, PackedField};",
                        "use binius_field::{Field, PackedField, WideMul};\nuse std::borrow::Cow;")
    code = replace_range(code, "\t\t// Round polynomial:", "\t\tlet coeffs =", part("claim"))
    code = replace_range(code, "fn words_of<", "/// The sampled evaluations", """fn words_of<P: PackedField>(
	buffer: &FieldBuffer<P, impl std::ops::Deref<Target = [P]>>,
) -> Cow<'_, [P]> {
	if buffer.log_len() >= P::LOG_WIDTH {
		Cow::Borrowed(buffer.as_ref())
	} else {
		Cow::Owned(vec![P::from_scalars(buffer.iter_scalars())])
	}
}

""")
    code = replace_range(code, "/// The sampled evaluations", "/// Folds `lo", part("cross") + "\n")
    code = replace_range(code, "\t\tlet period = 1usize << (shape.log_period - P::LOG_WIDTH);",
                         "\t} else {\n\t\tlet period_mask", part("fold"))
    ch = channel.read_text(encoding="utf8")
    ch = replace_range(ch, "\tfor (transparent, layout) in iter::zip", "\t// A masked opening", part("pair_claims"))
    ch = replace_range(ch, "\t\tlet s_prime = izip!", "\t\tchannel.send_one(s_prime);", "")
    ch = ch.replace("/// Proves the combined ZK BaseFold opening", part("pair") + "\n/// Proves the combined ZK BaseFold opening")
    if "fn reverse_and_pair" not in ch:
        raise ValueError("missing pair function")
    if "iter::" not in ch.split("#[cfg(test)]")[0]:
        ch = ch.replace("use std::{iter, ops::Deref};", "use std::ops::Deref;")
    for path, text in ((idx, code), (channel, ch)):
        path.write_text(text, encoding="utf8", newline="\n")


def prepare(tree):
    if (tree / ".git").exists() or tree in HERE.parents or not (tree / "b3-v7-source.sha256").is_file():
        raise ValueError("expected an isolated copy of v16")
    if "merkle_stream_trees" not in (tree / WRAP / "src/outer_merkle.rs").read_text():
        raise ValueError("apply stream_cap to v16 before joint")
    pcs(tree)
    for stage in ("shift", "spartan"):
        subprocess.run([sys.executable, "-B", str(HERE / stage / "prepare.py"), str(tree)], check=True)
    tests = tree / WRAP / "tests"
    for test in sorted(HERE.glob("*/check_*.rs")):
        with (tests / test.name).open("xb") as output:
            output.write(test.read_bytes().replace(b'include!("pair.rs");', (HERE / "pcs/pair.rs").read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    prepare(parser.parse_args().tree.resolve(strict=True))
