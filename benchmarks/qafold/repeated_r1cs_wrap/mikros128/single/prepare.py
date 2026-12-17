#!/usr/bin/env python3
"""Apply once to an isolated BLAKE3 tree after mikros128/prepare.py."""
import argparse
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
REL = Path("benchmarks/qafold/repeated_r1cs_wrap")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tree", type=Path)
    root = ap.parse_args().tree.resolve(strict=True)
    src = root / REL / "src"
    files = ("native.rs", "merge.rs", "single.rs")
    if ((root / ".git").exists() or (root / REL).resolve() in HERE.parents
            or not (root / "b3-v7-source.sha256").is_file()
            or any((src / f).exists() for f in files)):
        raise ValueError("Use a fresh disposable prepared copy")
    for flags in (["--dry-run"], []):
        for name in ("wiring.patch", "borrow.patch", "wrapper.patch"):
            subprocess.run(["patch", "-p1", "--batch", "--forward", "--fuzz=0", *flags, "-i", HERE/name],
                           cwd=root, check=True)
    for name in files:
        shutil.copyfile(HERE/name, src/name)


if __name__ == "__main__":
    main()
