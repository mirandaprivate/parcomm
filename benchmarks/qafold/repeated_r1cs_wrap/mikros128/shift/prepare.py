"""Install timing probes and shared shift keys in a disposable implicit tree."""
import argparse
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
REL = Path("benchmarks/qafold/repeated_r1cs_wrap")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tree", type=Path)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--profile-only", action="store_true")
    mode.add_argument("--optimize-only", action="store_true")
    args = ap.parse_args()
    tree = args.tree.resolve(strict=True)
    shift = tree / "binius/crates/prover/src/protocols/shift/key_collection"
    if ((tree / ".git").exists() or (tree / REL).resolve() in HERE.parents
            or not (tree / "b3-v7-source.sha256").is_file()
            or not (tree / REL / "src/implicit_compile.rs").is_file()
            or (shift / "shared.rs").exists()):
        raise ValueError("Expected a fresh tree prepared by implicit/prepare.py")
    instrumented = "fn shift_stats(" in (shift / "collection.rs").read_text()
    if args.optimize_only != instrumented:
        raise ValueError("Use --optimize-only exactly when the profile patch is installed")
    for name in ("profile", "shift"):
        if (args.profile_only and name == "shift") or (args.optimize_only and name == "profile"):
            continue
        for flags in (["--dry-run"], []):
            subprocess.run(["patch", "-p1", "--batch", "--forward", "--fuzz=0", *flags,
                            "-i", HERE / (name + ".patch")], cwd=tree, check=True)


if __name__ == "__main__":
    main()
