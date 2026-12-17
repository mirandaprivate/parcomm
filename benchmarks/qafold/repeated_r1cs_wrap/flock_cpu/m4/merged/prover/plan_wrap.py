#!/usr/bin/env python3
"""Check the public v7 launch policy and print the exact native plans for the four profiles."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from switch_policy import select_options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    args = parser.parse_args()
    tree = args.tree.resolve(strict=True)
    wrap = tree / "benchmarks/qafold/repeated_r1cs_wrap"
    sys.path.insert(0, str(wrap))
    from run_outer import arguments, plan_inner, require

    origin = Path(__file__).resolve().parents[1] / "plan_models.py"
    plans = json.loads(subprocess.check_output(
        [sys.executable, "-B", origin, tree, "--interleave-log", "7"]))
    profiles = json.loads((wrap / "model-capacities.json").read_bytes())
    require(set(profiles) == set(plans["profiles"]) == {"8b8", "8b16", "70b8", "70b16"},
            "unexpected public profiles")
    plans["objective"] = "8b8 pinned two switches, 128 columns"

    def parse(opts):
        with patch.object(sys, "argv", ["run_outer.py", *opts]):
            return arguments()

    with TemporaryDirectory(prefix="v7-policy-") as tmp:
        cap = Path(tmp) / "capacity.json"
        binary = tree / "prover-reference/model_zk"
        if not binary.is_file():
            binary = tree / "target/release/model_zk"
        for case, profile in plans["profiles"].items():
            require(profile["capacity"] == profiles[case], "capacity mismatch")
            cap.write_text(json.dumps(profiles[case]))
            old = profile["selected"]
            base = ["--outer-version=7", "--bin", str(binary), "--field", old["field"],
                    "--hidden-capacity", str(cap), "--packed-log", str(old["packed_log"]),
                    "--threads", "64", "--native-dir", tmp, "--description", "unused",
                    "--output", "unused", "--input", "-"]
            opts = base + ["--interleave-log=7", "--optimize-inner"]
            selected = select_options(parse(opts), opts, profiles)
            plan = plan_inner(parse(selected))
            if case != "8b8":
                require(opts == selected and plan == old and select_options(
                    parse(base), base, profiles) == base, f"unexpected change in {case}")
                continue

            require(plan in profile["candidates"] and old["merged_switches"] == 1
                    and old["terminal_log"] == 17 and old["native_proof_bytes"] == 6834781,
                    "wrong comparison plan")
            require((plan["merged_switches"], plan["terminal_log"], plan["query_rf_bits"],
                     plan["native_proof_bytes"]) == (2, 10, 100, 7682745)
                    and plan["opening_queries_and_rows"] == [[487, 33554432], [453, 262144], [424, 2048]],
                    "unexpected 8b8 geometry")
            require(plan_inner(parse(select_options(parse(base), base, profiles))) == plan,
                    "default launch must match the automatic policy")
            profile["selected"] = plan
            for suffix in (["--merged-switches=0"], ["--merged-switches", "1"],
                           ["--merged-switches=2"], ["--optimize-merged"],
                           ["--terminal-log=10", "--optimize-inner"], ["--interleave-log", "6"],
                           ["--packed-log=6"], ["--outer-version=5"]):
                explicit = base + suffix
                require(select_options(parse(explicit), explicit, profiles) == explicit,
                        f"changed explicit options {suffix}")
            for key in profiles[case]:
                other = dict(profiles[case])
                other[key] += 1
                cap.write_text(json.dumps(other))
                require(select_options(parse(opts), opts, profiles) == opts,
                        f"unexpected match with a different {key}")
    print(json.dumps(plans, indent=2))


if __name__ == "__main__":
    main()
