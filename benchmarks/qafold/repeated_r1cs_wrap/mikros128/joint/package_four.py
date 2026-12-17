#!/usr/bin/env python3
"""Build an offline delta from the approved v16 archive. Test reconstruction before export."""
import argparse
import difflib
import hashlib
from pathlib import Path
import subprocess
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
WRAP = Path("benchmarks/qafold/repeated_r1cs_wrap")
BASE = HERE.parents[1] / "build/stream-cap-8b-20261216/source.tar.gz"
BASE_HASH = "ac55d944e33956c73fea1108da45d0f454cfff8884e4bf93c23ab448c0b7296f"
BASE_NAME = "parcomm-v16-stream-cap-8b-20261216-source.tar.gz"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(cwd, *args):
    subprocess.run(args, cwd=cwd, check=True)


def once(text, anchor, replace):
    if text.count(anchor) != 1:
        raise ValueError(f"unexpected runner near {anchor!r}")
    return text.replace(anchor, replace)


def runner(text):
    text = once(text, "each 8B input", "each of the four 8B and 70B inputs")
    text = once(text, "cp manifest.sha256 evidence/", """cp manifest.sha256 patch-base.sha256 patched.sha256 evidence/
(cd "$HOME"; sha256sum -c "$OLDPWD/patch-base.sha256")
[[ ! -e tree && ! -e run_model.py && ! -e smoke.py ]]
tar -xzf "$HOME/""" + BASE_NAME + """" ./tree ./run_model.py ./smoke.py
patch --batch --forward --fuzz=0 -s -p1 <joint.patch
sha256sum --quiet -c patched.sha256""")
    text = once(text, "if ((avail >= 209715200))", """local threshold=209715200
        if [[ "$1" == 70b* ]]; then threshold=367001600; fi
        if ((avail >= threshold))""")
    # Cargo's integration-test targets can also build a CLI with dev features.
    # Restore and hash-check the original release binary after running the tests.
    text = once(text, "--lib -- --test-threads=1", """--lib --test check_joint_pcs --test check_stream_mask -- --test-threads=1
    cargo build --manifest-path "$s/Cargo.toml" --release --offline --locked --features outer-packed-guard --bin model_zk""")
    text = once(text, "stage python3 -B smoke.py", """sha256sum --quiet -c evidence/binaries.sha256
for testname in all_rounds_match_the_old_prover fused_transparent_matches_scalar_claims stream_mask_preserves_all_encoded_symbols; do
    grep -q "^test $testname .* ok$" evidence/tests.log
done
stage python3 -B smoke.py""")
    text = once(text, "for k in 8b8 8b16; do", "for k in 8b8 8b16 70b8 70b16; do")
    return once(text, "cp run.log evidence/runner.log", """sha256sum --quiet -c patched.sha256
cp run.log evidence/runner.log""")


def build(tree, output):
    if sha(BASE) != BASE_HASH:
        raise ValueError("stream_cap source mismatch")
    if output.exists():
        raise FileExistsError(output)
    run(tree, "sha256sum", "--quiet", "-c", HERE.parents[1]/"build/joint-v16-20261216/joint.sha256")
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        bundle = stage / "bundle"
        bundle.mkdir()
        (bundle / "patch-base.sha256").write_text(f"{BASE_HASH}  {BASE_NAME}\n")
        run(stage, "tar", "-xzf", BASE)
        run(stage, "sha256sum", "--quiet", "-c", "manifest.sha256")
        (bundle / "run_once.sh").write_text(runner((stage/"run_once.sh").read_text()))
        run(bundle, "bash", "-n", "run_once.sh")
        drv = stage / "run_model.py"
        fixed = once(drv.read_text(), "('8b8','8b16')", "('8b8','8b16','70b8','70b16')")
        compile(fixed, str(drv), "exec")
        files = {Path("run_model.py"): fixed}
        for name in ["iop-prover/src/basefold/channel.rs", "iop-prover/src/basefold/index_rounds.rs",
                     "prover/src/protocols/shift/key_collection/shared.rs", "prover/src/protocols/shift/phase_2.rs",
                     "spartan-prover/src/lib.rs", "spartan-prover/src/wiring.rs",
                     "spartan-prover/src/wrapper/zk_wrapped_prover_channel.rs"]:
            rel = Path("binius/crates") / name
            files[Path("tree")/rel] = (tree/rel).read_text()
        for name in ("check_joint_pcs.rs", "support/reference_index.rs"):
            rel = WRAP / "tests" / name
            files[Path("tree")/rel] = (tree/rel).read_text()
        with (bundle/"joint.patch").open("w") as patch:
            for rel, new in files.items():
                path = stage / rel
                old = path.read_text() if path.is_file() else ""
                if old == new:
                    raise ValueError(rel)
                patch.writelines(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                 f"a/{rel}" if old else "/dev/null", f"b/{rel}", n=3))
        with (bundle/"joint.patch").open("rb") as f:
            subprocess.run(["patch", "--batch", "--forward", "--fuzz=0", "-s", "-p1"],
                           cwd=stage, stdin=f, check=True)
        run(stage / "tree", "sha256sum", "--quiet", "-c", HERE.parents[1]/"build/joint-v16-20261216/joint.sha256")
        for rel, new in files.items():
            if (stage / rel).read_text() != new:
                raise ValueError(rel)
        with (bundle/"patched.sha256").open("w") as inventory:
            targets = [drv, stage/"smoke.py"] + [p for p in (stage/"tree").rglob("*") if p.is_file()]
            for p in sorted(targets):
                print(sha(p), p.relative_to(stage), sep="  ", file=inventory)
        run(stage, "sha256sum", "--quiet", "-c", bundle/"patched.sha256")
        items = sorted(bundle.iterdir())
        with (bundle/"manifest.sha256").open("w") as manifest:
            for p in items:
                print(sha(p), p.name, sep="  ", file=manifest)
        output.mkdir(mode=0o700)
        archive = output / "source.tar.gz"
        run(bundle, "tar", "--sort=name", "--mtime=@0", "--owner=0", "--group=0", "--numeric-owner",
            "-czf", archive, ".")
        (output/"source.sha256").write_text(f"{sha(archive)}  source.tar.gz\n")
        with tarfile.open(archive, "r:gz") as t:
            print(t.getnames())
        print(len(targets), "checked files", sha(archive), archive.stat().st_size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.tree.resolve(strict=True), args.out.resolve())
