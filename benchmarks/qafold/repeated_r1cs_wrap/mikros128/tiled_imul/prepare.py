#!/usr/bin/env python3
"""Tile the IntMul variable-base leaves in a prepared v11+ tree."""
import argparse
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
SOURCE = Path("binius/crates/prover/src/protocols/intmul/witness.rs")


def prepare(tree):
    tree = tree.resolve(strict=True)
    path = tree / SOURCE
    if ((tree / ".git").exists() or tree in HERE.parents
            or not (tree / "b3-v7-source.sha256").is_file()
            or not path.is_file() or path.resolve() != path
            or "borrow_leaves: bool" not in path.read_text()
            or not (tree / "benchmarks/qafold/binary_wrap/src/karatsuba.rs").is_file()):
        raise ValueError("expected a disposable v11+ tree with the intmul patch")
    patch = HERE / "tiled.patch"
    affected = [line[6:] for line in patch.read_text().splitlines() if line.startswith("+++ b/")]
    if affected != [SOURCE.as_posix()]:
        raise ValueError("unexpected target in IntMul patch")
    for flags in (["--dry-run"], []):
        subprocess.run(["patch", "-p1", "--batch", "--forward", "--fuzz=0", *flags,
                        "-i", patch], cwd=tree, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    prepare(parser.parse_args().tree)
