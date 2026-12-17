#!/usr/bin/env python3
"""Verify both versions of every archived pair with a fresh model_zk build."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("bin_dir", type=Path, help="directory of model-v10, model-v11, model-v12")
    args = parser.parse_args()
    env = {k: v for k, v in os.environ.items() if not k.startswith("PARCOMM_")}
    env.update(RAYON_NUM_THREADS="1", PARCOMM_OUTER_TREE_CACHE_BYTES=str(256 << 20))
    for pair, start in (("finalpair", 10), ("widepair", 10), ("sharedpair", 11), ("sharedwide", 11)):
        folder = args.archive / pair
        for field in ("f65521-ext8", "koalabear-ext4"):
            for version in (start, start + 1):
                name = f"{field}-v{version}"
                record = json.loads((folder / (name + ".json")).read_bytes())
                binary = (args.bin_dir / f"model-v{version}").resolve(strict=True)
                prior, claims, proof = (folder / name / path for path in
                                        ("zk-commitment.json", "zk-claims.json", "proof.bin"))
                if sha(proof) != record["sha256"]:
                    raise ValueError(f"invalid proof checksum in {pair}/{name}")
                call = subprocess.run([binary, "verify-outer", prior, claims, proof],
                                      env=env, stdin=subprocess.DEVNULL, capture_output=True, check=True)
                result = json.loads(call.stdout)
                if not (result["verified"] and result["zk"] and result["fri_queries"] == 232
                        and result["backend"] == f"parcomm-single-packed-v{version}"
                        and result["proof_bytes"] == proof.stat().st_size):
                    raise ValueError(f"failed to verify {pair}/{name}")
                # Never replace the verifier time in the original paired run.
                print(json.dumps(dict(pair=pair, field=field, version=version, verified=True,
                                      binary_sha256=sha(binary), proof_sha256=record["sha256"])),
                      flush=True)


if __name__ == "__main__":
    main()
