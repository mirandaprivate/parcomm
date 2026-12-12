#!/usr/bin/env python3
"""Small local v7 comparisons, with the same private matrices and points per field."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    parser.add_argument("native", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--selected-only", action="store_true", help="only test v7 cross-format planning")
    args = parser.parse_args()
    os.umask(0o077)
    wrap = args.tree.resolve(strict=True) / "benchmarks/qafold/repeated_r1cs_wrap"
    exe = (args.tree / "target/release/model_zk").resolve(strict=True)
    sys.path.insert(0, str(wrap))
    from run_collection_wrap import CASES, SAMPLED_SHAPES, sample_matrices, save
    from run_outer import FIELDS, require
    from test_outer import check_public, negative_cases, private_points

    for key in ("GFNI", "CUT_LOG", "DIRECT_FRI", "FUSE_NTT", "M4_LEVEL",
                "BORROW_SCHEDULE", "OUTER_TREE_CACHE_BYTES"):
        os.environ.pop("PARCOMM_" + key, None)
    args.output.mkdir(parents=True, exist_ok=False)
    capacity = dict(slots=8, dimension_log=9, logical_log=14, max_entries=14400)
    for field in FIELDS:
        width = CASES[field][2]
        _, stream = sample_matrices(width, SAMPLED_SHAPES)
        entries = len(stream) // width
        with tempfile.TemporaryDirectory(prefix="v7-compare-") as temp:
            work = Path(temp)
            save(work / "description.json", dict(format="parcomm-dense-bva-stream-description",
                 storage_dtype=f"i{width * 8}", shapes=SAMPLED_SHAPES, stream_bytes=len(stream),
                 layout=dict(logical_entries=1 << (entries - 1).bit_length())))
            save(work / "capacity.json", capacity)
            save(work / "points.json", private_points(width, SAMPLED_SHAPES))
            (work / "input.bin").write_bytes(stream)
            for policy, flags in (("one", ["--merged-switches", "1"]),
                                  ("two", ["--merged-switches", "2"]),
                                  ("auto", ["--optimize-merged"]),
                                  ("legacy", ["--terminal-log", "7"]),
                                  ("selected", ["--optimize-inner"])):
                if args.selected_only and policy != "selected":
                    continue
                label = field + "-" + policy
                public = args.output / label
                cmd = [sys.executable, "-B", wrap / "run_outer.py", "--bin", exe,
                       "--native-dir", args.native.resolve(strict=True), "--outer-version", "7",
                       "--field", field, "--input", work / "input.bin", "--description", work / "description.json",
                       "--hidden-capacity", work / "capacity.json", "--private-points", work / "points.json",
                       "--output", public, "--threads", str(args.threads), "--packed-log", "4",
                       "--chunk-log", "14", "--interleave-log", "7" if policy == "legacy" else "3", *flags]
                print("Begin", label, flush=True)
                record = json.loads(subprocess.check_output(cmd, stdin=subprocess.DEVNULL))
                native, outer = record["native"], record["wrapper"]
                config = dict(chunk_log=14, interleave_log=7, packed_log=4, terminal_log=7, query_rf_bits=100)
                if policy != "legacy":
                    plan = native["plan"]
                    if policy == "selected":
                        require(plan["merged_switches"] == 0, "expected original wire on the small fixture")
                        config.update(interleave_log=5, terminal_log=6 if width == 1 else 7)
                    else:
                        switches = 2 if policy == "two" else 1
                        columns = 5 if policy == "auto" else 3
                        terminal = 14 - (3 if width == 1 else 2) - (1 + switches) * columns
                        config.update(interleave_log=columns, merged_switches=switches, terminal_log=terminal)
                        require(outer["decide_levels"] == switches, "switch count mismatch")
                    require(plan["native_proof_bytes"] == native["proof_bytes"]
                            and outer["opening_queries_and_rows"] == plan["opening_queries_and_rows"],
                            "plan mismatch")
                check_public(public, field, capacity, args.threads, record, [stream[:64]], 7, config=config)
                save(args.output / (label + ".json"), record)
                if policy == "two":
                    rejected = negative_cases(exe, public, work,
                                              ("switch_policy", "bit_flip", "projection_flip"), version=7)
                    save(args.output / (label + "-rejections.json"), rejected)
                print("Verified", label, round(record["total_prover_seconds"], 3), flush=True)


if __name__ == "__main__":
    main()
