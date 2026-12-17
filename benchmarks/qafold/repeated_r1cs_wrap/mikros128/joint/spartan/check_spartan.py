#!/usr/bin/env python3
"""Run the two Spartan differential tests using the v16 wrapper's locked release dependencies."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

WRAP = Path("benchmarks/qafold/repeated_r1cs_wrap")
DEPS = ("binius_alloc binius_field binius_math binius_spartan_frontend "
        "binius_spartan_verifier binius_utils itertools rand smallvec tracing").split()


def harness(tree):
    crates = tree / "binius/crates"
    src = crates / "spartan-prover/src"
    wiring = (src / "wiring.rs").read_text(encoding="utf8")
    lib = (src / "lib.rs").read_text(encoding="utf8")
    helpers = (crates / "math/src/test_utils.rs").read_text(encoding="utf8")
    # The wrapper does not enable binius_math/test-utils. Use its exact generators
    # without compiling the proptest suite or resolving any dev dependencies.
    marker = "#[cfg(test)]\nmod tests {"
    helpers = helpers[:helpers.index(marker)]
    body = wiring[:wiring.index(marker)]
    generators = wiring[wiring.index("fn generate_random_constraints("):
                        wiring.index("/// Evaluate the wiring MLE using")]
    pack = lib[lib.index("fn pack_and_blind_witness<"):]
    tests = wiring[wiring.index("#[test]\n\tfn joint_mixed_segments_match_slow_wiring()"):
                   wiring.index("#[test]\n\tfn test_wiring_transpose_equivalence()")]
    tests = tests.replace("use binius_math::test_utils::", "use crate::test_utils::")
    if tests.count("#[test]") != 2 or "fn committed_transposes(" not in body:
        raise ValueError("expected both differential tests in the joint Spartan overlay")
    return """
use std::iter::repeat_n;
use binius_alloc::{Allocator, CollectIntoAllocVec, VecLike};
use binius_field::{Field, PackedField};
use binius_math::{FieldBuffer, FieldVec};
use binius_spartan_verifier::constraint_system::BlindingInfo;
use itertools::chain;
use rand::CryptoRng;
use binius_utils::rayon::prelude::*;
""" + pack + "\nmod test_utils {\n" + helpers + "\n}\nmod wiring {\n" + body + """
mod tests {
    use super::*;
    use crate::test_utils::{B128, Packed128b, random_scalars};
    use binius_alloc::GlobalAllocator;
    use binius_field::Random;
    use rand::prelude::*;
    use smallvec::SmallVec;
""" + generators + tests + "\n}\n}\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    tree = parser.parse_args().tree.resolve(strict=True)
    source = harness(tree)
    report = subprocess.check_output([
        "cargo", "build", "--release", "--offline", "--locked", "--features", "outer-packed-guard",
        "--manifest-path", str(tree / WRAP / "Cargo.toml"), "--bin", "model_zk",
        "--message-format=json-render-diagnostics",
    ], cwd=tree, text=True)
    deps = {}
    for line in report.splitlines():
        obj = json.loads(line)
        if obj["reason"] != "compiler-artifact":
            continue
        name = obj["target"]["name"]
        # The v16 wrapper uses rand 0.8 and 0.10. Spartan uses 0.10.
        if name == "rand" and "@0.10." not in obj["package_id"]:
            continue
        for path in obj["filenames"]:
            if path.endswith(".rlib") and name in DEPS:
                deps[name] = Path(path)
    missing = set(DEPS) - deps.keys()
    if missing:
        raise RuntimeError(f"missing wrapper dependencies: {sorted(missing)}")
    with TemporaryDirectory(prefix="joint-spartan-") as tmp:
        path = Path(tmp) / "spartan.rs"
        exe = Path(tmp) / "check"
        path.write_text(source, encoding="utf8")
        args = ["rustc", "--edition=2024", "--test", "-Ctarget-cpu=native", "-Copt-level=3",
                "-Adead_code", "-L", f'dependency={deps["binius_math"].parent}']
        for dep in DEPS:
            args.extend(["--extern", f"{dep}={deps[dep]}"])
        subprocess.run([*args, str(path), "-o", str(exe)], cwd=tree, check=True)
        subprocess.run([str(exe), "--test-threads=1"], cwd=tree, check=True)


if __name__ == "__main__":
    main()
