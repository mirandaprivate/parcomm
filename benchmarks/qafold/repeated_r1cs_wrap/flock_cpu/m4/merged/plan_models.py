#!/usr/bin/env python3
"""Compute exact private QAFold wire lengths from four public model capacities."""
import argparse
import json
from pathlib import Path
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    parser.add_argument("--interleave-log", type=int, choices=range(1, 8), default=7,
                        help="minimum column log for both wire formats")
    args = parser.parse_args()
    tree = args.tree.resolve(strict=True)
    wrap = tree / "benchmarks/qafold/repeated_r1cs_wrap"
    sys.path.insert(0, str(wrap))
    from run_outer import ranked_candidates, plan_inner, require
    cases = json.loads((wrap / "model-capacities.json").read_bytes())
    fields = {"8": "f65521-ext8", "16": "koalabear-ext4"}
    profiles = {}
    with tempfile.TemporaryDirectory(prefix="public-plan-") as tmp:
        cap = Path(tmp) / "capacity.json"
        for model, packed in (("8b", 4), ("70b", 6)):
            for bits, field in fields.items():
                label = model + bits
                cap.write_text(json.dumps(cases[label]))
                cfg = argparse.Namespace(bin=tree / "target/release/model_zk", hidden_capacity=cap,
                                         outer_version=7, field=field, packed_log=packed,
                                         interleave_log=7, terminal_log=10)
                original = plan_inner(cfg)
                cfg.terminal_log = None
                cfg.optimize_inner = True
                cfg.interleave_log = args.interleave_log
                plans = ranked_candidates(cfg)
                selected = plan_inner(cfg)
                require(selected == plans[0] and selected["native_proof_bytes"] ==
                        min(p["native_proof_bytes"] for p in plans), "wrong candidate")
                profiles[label] = dict(capacity=cases[label], legacy_best_at_128=original,
                                       selected=selected, candidates=plans)
    print(json.dumps(dict(objective="private_native_proof_bytes", min_interleave_log=args.interleave_log,
                          version=7, profiles=profiles), indent=2))


if __name__ == "__main__":
    main()
