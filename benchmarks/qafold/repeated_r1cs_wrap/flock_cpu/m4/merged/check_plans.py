#!/usr/bin/env python3
"""Cross-check automatic v7 selection with exhaustive Rust planner output."""
from argparse import Namespace
import json
from pathlib import Path
import subprocess
import sys
import tempfile

tree = Path(sys.argv[1]).resolve(strict=True)
wrap = tree / "benchmarks/qafold/repeated_r1cs_wrap"
sys.path.insert(0, str(wrap))
from run_outer import Failure, plan_inner, require


def reject(cfg, **updates):
    try:
        plan_inner(Namespace(**{**vars(cfg), **updates}))
    except Failure:
        return
    raise AssertionError(f"accepted {updates}")


cases = json.loads((wrap / "model-capacities.json").read_bytes())
cases.update({key: dict(slots=8, dimension_log=9, logical_log=14, max_entries=14400)
              for key in ("small8", "small16")})
with tempfile.TemporaryDirectory() as tmp:
    cap = Path(tmp) / "capacity.json"
    for label, capacity in cases.items():
        cap.write_text(json.dumps(capacity))
        cfg = Namespace(bin=tree / "target/release/model_zk", hidden_capacity=cap, outer_version=7,
                        field="f65521-ext8" if label.endswith("8") else "koalabear-ext4",
                        packed_log=6 if label.startswith("70b") else 4,
                        interleave_log=7, terminal_log=None, optimize_inner=True)
        def native(op, width, depth):
            proc = subprocess.run([cfg.bin, op, cfg.field, cap, str(cfg.packed_log), str(width), str(depth)],
                                  capture_output=True)
            require(proc.returncode in (0, 1), "unexpected native exit")
            return json.loads(proc.stdout) if proc.returncode == 0 else None

        def rank(p):
            return p["native_proof_bytes"], -p["interleave_log"], p["merged_switches"]

        merged = [p for width in range(1, 8) for depth in (1, 2)
                  if (p := native("plan-merged", width, depth))]
        for floor in range(1, 8):
            cfg.interleave_log = floor
            allowed = [p for p in merged if p["interleave_log"] >= floor]
            original = native("plan-inner", floor, 10)
            require(plan_inner(cfg) == min(original + allowed, key=rank), "cross-format mismatch")
            direct = Namespace(**{**vars(cfg), "optimize_inner": False, "optimize_merged": True})
            if allowed:
                require(plan_inner(direct) == min(allowed, key=rank), "merged-only mismatch")
            else:
                reject(direct)
        reject(cfg, interleave_log=0)
        reject(cfg, interleave_log=8)
        reject(cfg, packed_log=7)
        reject(cfg, merged_switches=1)
        reject(direct, outer_version=5)
        reject(direct, terminal_log=7)
        reject(direct, optimize_inner=True)
        print(label, "passed, seven width floors, two policies and seven invalid options")
