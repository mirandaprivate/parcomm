"""Link the private shift routines against the wrapper's locked dependencies.

The stripped offline tree omits unrelated Binius benchmark dependencies.
Use its existing Cargo artifact paths to build just the differential check.
"""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
REL = Path("benchmarks/qafold/repeated_r1cs_wrap")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    args = parser.parse_args()
    tree = args.tree.resolve(strict=True)
    src = tree / "binius/crates/prover/src"
    artifacts = subprocess.check_output([
        "cargo", "build", "--offline", "--locked", "--release", "--features", "outer-single-packed",
        "--manifest-path", str(tree / REL / "Cargo.toml"), "--bin", "model_zk",
        "--message-format=json"], cwd=tree, text=True)
    deps = {}
    for line in artifacts.splitlines():
        obj = json.loads(line)
        if obj["reason"] != "compiler-artifact":
            continue
        for f in obj["filenames"]:
            if f.endswith(".rlib"):
                deps[obj["target"]["name"]] = Path(f)
    with TemporaryDirectory(prefix="shift-test-") as temp:
        path = Path(temp) / "main.rs"
        path.write_text(
            'pub use binius_prover::fold_word;\n'
            f'#[path={json.dumps(str(src/"rows.rs"))}] mod rows;\n'
            f'mod protocols {{ #[path={json.dumps(str(src/"protocols/shift/mod.rs"))}] pub mod shift; }}\n'
            + (HERE / "differential.rs").read_text())
        args = ["rustc", "--edition=2024", "-Ctarget-cpu=native", "-Copt-level=2",
                "-Adead_code", "-Aunused_imports", "-L", f'dependency={deps["binius_prover"].parent}']
        for dep in ("binius_alloc binius_core binius_field binius_ip binius_ip_prover binius_math "
                    "binius_utils binius_verifier binius_prover bytemuck bytes itertools tracing").split():
            args.extend(["--extern", f"{dep}={deps[dep]}"])
        exe = Path(temp) / "check"
        subprocess.run([*args, str(path), "-o", str(exe)], cwd=tree, check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    main()
