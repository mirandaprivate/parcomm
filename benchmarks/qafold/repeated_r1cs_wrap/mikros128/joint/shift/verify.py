#!/usr/bin/env python3
"""Run the Shift differential fixture with v16 dependencies and two template widths."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "shift"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"unexpected fixture: {old!r}")
    return text.replace(old, new)


def fixture(tree, tmp):
    # Use the same offline artifact lookup and rustc flags as check_shift.py.
    compiler = (BASE / "check_shift.py").read_text(encoding="utf8")
    compiler = replace_once(compiler, 'src = tree / "binius/crates/prover/src"', "src = HERE")
    compiler = replace_once(compiler, '"outer-single-packed"', '"outer-packed-guard"')
    (tmp / "check_shift.py").write_text(compiler, encoding="utf8")
    source = tree / "binius/crates/prover/src"
    shutil.copyfile(source / "rows.rs", tmp / "rows.rs")
    shift = tmp / "protocols/shift"
    shutil.copytree(source / "protocols/shift", shift)
    phase = shift / "phase_2.rs"
    if "run_sumcheck_prefix(" not in phase.read_text(encoding="utf8"):
        raise ValueError("apply joint/shift/prepare.py first")
    with phase.open("a", encoding="utf8") as out:
        out.write("\n" + (HERE / "padding.rs").read_text(encoding="utf8"))

    # Eleven words force both complete packs and straddling packs on four lanes.
    # Keep the final two-word family valid by adding the high wire after cloning.
    original = (BASE / "differential.rs").read_text(encoding="utf8")
    wide = original.replace("3 + 3 * n", "11 + 11 * n")
    for old, new in (
        ("n_private: 3,", "n_private: 11,"),
        ("ports, 3)", "ports, 11)"),
        ("private(3)", "private(11)"),
        ("let t = Arc::new(t);",
         "t.zero_constraints[0].0[0].push(Term::plain(private(10)));\n    let t = Arc::new(t);"),
        ("fn main() {", "pub fn main() {"),
    ):
        wide = replace_once(wide, old, new)
    main = replace_once(original, "fn main() {", """fn main() {
    protocols::shift::phase_2::compare_padding::<F>();
    protocols::shift::phase_2::compare_padding::<PackedGhash4x128b>();
    println!("Matched selector messages and folds for 22 padded configurations.");
    wide::main();""")
    (tmp / "differential.rs").write_text(main + "\nmod wide {\n    use crate::protocols;\n" + wide + "\n}\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    tree = parser.parse_args().tree.resolve(strict=True)
    with TemporaryDirectory(prefix="joint-shift-") as folder:
        tmp = Path(folder)
        fixture(tree, tmp)
        subprocess.run([sys.executable, "-B", tmp / "check_shift.py", tree], check=True)
