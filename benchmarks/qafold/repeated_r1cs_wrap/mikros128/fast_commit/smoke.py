#!/usr/bin/env python3
"""Exercise the whole v16 CLI with a tiny private input for each supported field."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def smoke(tree, binary, native):
    src = tree / "benchmarks/qafold/repeated_r1cs_wrap"
    sys.path.insert(0, str(src))
    from run_collection_wrap import CASES, SHAPES, sample_matrices, save
    from run_outer import FIELDS, check_fri_policy, Failure
    from test_outer import private_points

    for field in FIELDS:
        width = CASES[field][2]
        _, stream = sample_matrices(width, SHAPES)
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            save(work/"description.json", dict(format="parcomm-dense-bva-stream-description",
                storage_dtype=f"i{width*8}", shapes=SHAPES, stream_bytes=len(stream),
                layout=dict(logical_entries=1 << (len(stream)//width-1).bit_length())))
            save(work/"capacity.json", dict(slots=2, dimension_log=5, logical_log=10, max_entries=900))
            save(work/"points.json", private_points(width, SHAPES))
            (work/"input.bin").write_bytes(stream)
            args = [sys.executable, "-B", src/"run_outer.py", "--bin", binary,
                    "--outer-version", "16", "--native-dir", native, "--field", field,
                    "--description", work/"description.json", "--input", work/"input.bin",
                    "--hidden-capacity", work/"capacity.json", "--private-points", work/"points.json",
                    "--threads", "4", "--chunk-log", "10", "--interleave-log", "2",
                    "--packed-log", "4", "--tree-cache-mib", "256", "--merged-switches", "2",
                    "--output", work/"public"]
            receipt = json.loads(subprocess.check_output(args, stdin=subprocess.DEVNULL))
            assert receipt["verified"] and receipt["backend"] == "parcomm-single-packed-v16"
            assert receipt["native"]["merged_switches"] == 2
            for side in ("wrapper", "verifier"):
                part = receipt[side]
                assert part["outer_merkle_hash"] == part["outer_fiat_shamir"] == "blake3-256"
                check_fri_policy(part)
                for key in ("outer_merkle_hash", "outer_fiat_shamir"):
                    try:
                        check_fri_policy(dict(part, **{key: "sha256"}))
                    except Failure:
                        continue
                    raise AssertionError(f"receipt accepted incorrect {key}")
            assert {f.name for f in (work/"public").iterdir()} == {
                "zk-claims.json", "zk-commitment.json", "proof.bin"}
            assert (work/"public/proof.bin").read_bytes().startswith(b"PCB3V016")
            print("Verified v16 CLI", field, flush=True)


if __name__ == "__main__":
    smoke(*(Path(x).resolve(strict=True) for x in sys.argv[1:]))
