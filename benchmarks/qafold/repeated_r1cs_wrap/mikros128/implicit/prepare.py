#!/usr/bin/env python3
"""Install the implicit implementation in a disposable v10 build tree."""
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
    files = {
        "implicit.rs": root / "binius/crates/core/src/constraint_system/implicit.rs",
        "compile.rs": root / REL / "src/implicit_compile.rs",
        "capacity.rs": root / REL / "src/template_capacity.rs",
        "model_schedules.csv": root / REL / "src/model_schedules.csv",
    }
    if ((root/".git").exists() or (root/REL).resolve() in HERE.parents
            or not (root/"b3-v7-source.sha256").is_file()
            or not (root/REL/"src/single.rs").is_file()
            or any(f.exists() for f in files.values())):
        raise ValueError("Expected a fresh tree prepared with single/prepare.py")
    for flags in (["--dry-run"], []):
        for patch in ("system.patch", "wiring.patch", "prover.patch"):
            subprocess.run(["patch", "-p1", "--batch", "--fuzz=0", "--forward",
                            *flags, "-i", HERE/patch], cwd=root, check=True)
    for name, dest in files.items():
        shutil.copyfile(HERE/name, dest)
    with (root/REL/"src/single.rs").open("a") as source:
        source.write('\n#[cfg(test)]\n#[path = "template_capacity.rs"]\nmod template_capacity;\n')


if __name__ == "__main__":
    main()
