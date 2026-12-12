"""Check the frozen v7 binary without any optimization overrides."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    parser.add_argument("native_dir", type=Path)
    parser.add_argument("previous_verifier", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    args.tree = args.tree.resolve(strict=True)
    args.native_dir = args.native_dir.resolve(strict=True)
    args.baseline = args.tree / "target/release/model_zk"
    verifier = args.previous_verifier.resolve(strict=True)
    sys.path.insert(0, str(args.tree / "benchmarks/qafold/repeated_r1cs_wrap"))
    from profile_variants import fixture, run
    from run_outer import (BATCH_LOGS, FIELDS, check_frame, check_fri_policy,
                           check_projected_ports, proof_hash, require, stage_statements)
    from test_outer import PUBLIC, negative_cases

    for key in list(os.environ):
        if key.startswith("PARCOMM_"):
            del os.environ[key]
    args.dimension_log, args.slots, args.logical_log = 9, 8, 14
    require(proof_hash(args.baseline) != proof_hash(verifier), "expected the previous verifier")
    print("fixed", proof_hash(args.baseline), "previous", proof_hash(verifier), flush=True)
    for field in FIELDS:
        with tempfile.TemporaryDirectory() as td:
            public = Path(td)
            files = [public / name for name in PUBLIC]
            with tempfile.TemporaryDirectory() as scratch:
                tmp = Path(scratch)
                bundle = tmp / "native"
                config, _ = fixture(args, field, tmp, bundle)
                statement = stage_statements(config, bundle, *files[:2])
                env = dict(os.environ, RAYON_NUM_THREADS=str(args.threads),
                           PARCOMM_OUTER_CHIP_PROFILE="1", PARCOMM_OUTER_TREE_PROFILE="1")
                p = subprocess.run([args.baseline, "wrap-outer", bundle, *files],
                                   cwd=tmp, env=env, capture_output=True, stdin=subprocess.DEVNULL)
                require(p.returncode == 0, f"{field} default prover failed")
                data = json.loads(p.stdout)
                require(data["verified"] is True and data["zk"] is True
                        and data["backend"] == "parcomm-matrix-outer-v7"
                        and data["batch_logs"] == BATCH_LOGS, "wrong proof backend")
                check_fri_policy(data)
                check_projected_ports(data, field, 7)
                check_frame(files[2], statement, 7)
                # Only inspect fixed public parameters and kernel dispatch.
                require(b"merkle_cache_limit_bytes=33554432" in p.stderr, "wrong Merkle budget")
                require(b"borrowed=1" in p.stderr and re.search(rb"m4_parts log=0 words=\d+ raw=1", p.stderr),
                        "missing M4 single-instance or schedule optimization")
                require(b"direct_masked_fri=1" in p.stderr and b"fused_worker_ntt=1" in p.stderr,
                        "missing FRI kernels")
                gfni = b"gfni_word_axis=1" in p.stderr
            require(set(public.iterdir()) == set(files), "unexpected public files")
            # The private bundle has been released before the old verifier runs.
            checked = run(public, 7, verifier, 1, "verify-outer", *files)
            require(checked["proof_bytes"] == files[2].stat().st_size == data["proof_bytes"],
                    "proof length mismatch")
            with tempfile.TemporaryDirectory() as scratch:
                rejected = negative_cases(verifier, public, Path(scratch),
                                          cases=("bit_flip", "projection_flip"), version=7)
            print(field, "verified", data["proof_bytes"], "bytes, GFNI", gfni, "rejected", rejected,
                  flush=True)


if __name__ == "__main__":
    main()
