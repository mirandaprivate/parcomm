"""Apply the prover-only optimization to an isolated shared-key v10 checkout."""
import argparse
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    args = parser.parse_args()
    tree = args.tree.resolve(strict=True)
    protocols = tree / "binius/crates/prover/src/protocols"
    if ((tree / ".git").exists() or tree in HERE.parents
            or not (tree / "b3-v7-source.sha256").is_file()
            or not (protocols / "shift/key_collection/shared.rs").is_file()):
        raise ValueError("expected a disposable v10 tree prepared with shift/prepare.py")
    patch = HERE / "intmul.patch"
    paths = [tree / s[6:] for s in patch.read_text().splitlines() if s.startswith("+++ b/")]
    if len(paths) != 4 or any(not file.is_file() or file.resolve() != file for file in paths):
        raise ValueError("expected four regular source files")
    for flags in (["--dry-run"], []):
        subprocess.run(["patch", "-p1", "--batch", "--forward", "--fuzz=0", *flags,
                        "-i", patch], cwd=tree, check=True)


if __name__ == "__main__":
    main()
