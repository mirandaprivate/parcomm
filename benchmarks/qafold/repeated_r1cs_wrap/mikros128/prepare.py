"""Apply packing experiments after prepare_b3.sh, in an isolated build tree only."""
import argparse
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
WRAP = Path("benchmarks/qafold/repeated_r1cs_wrap")


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("unexpected base source: " + old)
    return text.replace(old, new)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    parser.add_argument("--control-only", action="store_true")
    args = parser.parse_args()
    tree = args.tree.resolve(strict=True)
    folder = tree / WRAP
    if folder.resolve() == HERE.parent or not (tree / "b3-v7-source.sha256").is_file():
        raise SystemExit("use a disposable copy of the BLAKE3 v7 tree")
    subprocess.run(["sha256sum", "--quiet", "-c", "b3-v7-source.sha256"], cwd=tree, check=True)
    versions = {8: "outer-packed-control"}
    if not args.control_only:
        versions[9] = "outer-packed-sums"
        subprocess.run(["patch", "-p1", "--batch", "--forward", "--fuzz=0", "-i",
                        HERE / "packed_sums.patch"], cwd=folder, check=True)
    for name in ["lib.rs", "Cargo.toml", "hidden_query.rs", "packed_control_tests.rs"]:
        src = HERE.parent / "opening_gadgets" / name
        shutil.copyfile(src, folder / "opening_gadgets" / name)
    cargo = folder / "Cargo.toml"
    anchor = 'outer-grouped-products = ["outer-paired-operations"]'
    extra = '\nouter-packed-control = ["outer-grouped-products", "opening-gadgets/packed-control-v8"]'
    if 9 in versions:
        extra += '\nouter-packed-sums = ["outer-packed-control"]'
    cargo.write_text(replace_once(cargo.read_text(), anchor, anchor + extra))
    outer = folder / "src/outer.rs"
    prefix = 'const PROTOCOL: (&str, &[u8; 8], &[u8]) = '
    dispatch = 'const _: () = assert!(cfg!(feature = "outer-packed-control") == opening_gadgets::PACKED_CONTROL_V8);\n'
    dispatch += prefix
    for version, feature in reversed(versions.items()):
        dispatch += f'''if cfg!(feature = "{feature}") {{
    (
        "parcomm-matrix-outer-v{version}",
        b"PCB3V{version:03}",
        b"ParComm/M4/collection-v4/outer-matrix/v{version}",
    )
}} else '''
    guard = 'const _: () = assert!(!opening_gadgets::PACKED_CONTROL_V8);\n'
    # The frozen v7 package predates this guard. A fresh build includes it.
    outer.write_text(replace_once(outer.read_text().replace(guard, ""), prefix, dispatch))
    for name in ("run_outer.py", "test_outer.py"):
        path = folder / name
        text = replace_once(path.read_text(), "(1, 2, 3, 4, 5, 6, 7)", str(tuple(range(1, max(versions) + 1))))
        text = text.replace("(5, 7)", str((5, 7, *versions))).replace("version == 7", "version >= 7")
        path.write_text(text)


if __name__ == "__main__":
    main()
