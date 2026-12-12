#!/usr/bin/env python3
"""Compare the size planner against real private opening bytes, without running the outer prover."""
import argparse
import json
from pathlib import Path
import tempfile

from profile_variants import fixture
from run_outer import FIELDS, native_prove, plan_inner, require


def check_size(bundle, native, plan):
    wire = (bundle / "proof.bin").read_bytes()
    offset = plan["native_proof_bytes"] - plan["interleaved_bytes"]
    merged = plan["merged_switches"] != 0
    magic = b"QAMERGE1" if merged else b"QAINTLV1"
    require(native["verified"] and len(wire) == plan["native_proof_bytes"]
            and wire[offset:offset + 8] == magic, "wrong private wire length or prefix")
    end = len(wire)
    for name in ("decide_bytes", "opening_bytes"):
        if merged and name == "opening_bytes":
            end -= 32  # the first folded witness root
        end -= plan[name] + 8
        require(int.from_bytes(wire[end:end + 8], "little") == plan[name], "wrong subproof size")


def check(args, field):
    with tempfile.TemporaryDirectory(prefix="check-packed-") as tmp:
        work = Path(tmp)
        baseline = work / "baseline"
        cfg, native = fixture(args, field, work, baseline, terminal_log=10)
        cfg.outer_version = 5
        cfg.interleave_log = 5
        chosen = plan_inner(cfg)
        cfg.interleave_log = chosen["interleave_log"]
        cfg.terminal_log = chosen["terminal_log"]
        tuned = work / "planned"
        actual = native_prove(cfg, work, tuned)
        check_size(tuned, actual, chosen)
        require((baseline / "claims.json").read_bytes() == (tuned / "claims.json").read_bytes(),
                "repacking changed an original MLE claim")
        require(actual["proof_bytes"] < native["proof_bytes"], "no reduction on the test fixture")
        require(any(q < n for q, n in chosen["opening_queries_and_rows"]), "no sampled round")
        print(json.dumps(dict(field=field, baseline_bytes=native["proof_bytes"],
                              measured_bytes=actual["proof_bytes"], plan=chosen)), flush=True)
        # At log 22 this covers sampled rows even in the second switch.
        cfg.interleave_log = 3
        for count in (1, 2):
            cfg.terminal_log = None
            cfg.merged_switches = count
            plan = plan_inner(cfg)
            cfg.terminal_log = plan["terminal_log"]
            bundle = work / f"merged-{count}"
            actual = native_prove(cfg, work, bundle)
            check_size(bundle, actual, plan)
            require((baseline / "claims.json").read_bytes() == (bundle / "claims.json").read_bytes(),
                    "merged switching changed an original MLE claim")
            if args.logical_log == 22:
                require(all(q < n for q, n in plan["opening_queries_and_rows"]), "expected sampled rows")
            print(json.dumps(dict(field=field, measured_bytes=actual["proof_bytes"], plan=plan)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, dest="baseline", required=True)
    parser.add_argument("--native-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--logical-log", type=int, choices=(18, 22), default=18)
    args = parser.parse_args()
    args.baseline = args.baseline.resolve(strict=True)
    args.dimension_log, args.slots = max(9, (args.logical_log - 1) // 2), 4
    for field in FIELDS:
        check(args, field)
