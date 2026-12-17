#!/usr/bin/env python3
"""Print the verified small-fixture measurements from compare.py to CSV."""
import csv
import hashlib
import json
import sys
from pathlib import Path

stages = ("wrapper_prover_seconds", "masked_m4_and_links_s", "spartan_and_joint_pcs_s",
          "merkle_build_s", "merkle_rebuild_s", "merkle_cached_bytes", "merkle_rebuilt_bytes",
          "setup_seconds", "proof_bytes", "peak_rss_kib")
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(["experiment", "field", "threads", "variant", *stages, "change_pct",
              "independent_verifier_seconds", "verifier_setup_s", "verified", "binary_sha256"])
for folder in map(Path, sys.argv[1:]):
    for field in ("f65521-ext8", "koalabear-ext4"):
        data = json.loads((folder / (field + ".json")).read_bytes())
        records = data["results"]
        base = records["baseline"]["wrapper"]
        for key, record in sorted(records.items()):
            w, v = record["wrapper"], record["verifier"]
            proof = (folder / field / key / "proof.bin").read_bytes()
            if not (data["verified"] and data["field"] == field
                    and w["verified"] and v["verified"] and w["zk"] and v["zk"]
                    and w["fri_queries"] == v["fri_queries"] == 232
                    and w["outer_pcs"] == v["outer_pcs"] == "masked-additive-fri-ghash128"
                    and len(proof) == v["proof_bytes"] == w["proof_bytes"] == base["proof_bytes"]
                    and hashlib.sha256(proof).hexdigest() == record["proof_sha256"]
                    and (key == "baseline" or set(record["rejected"]) == {"bit_flip", "projection_flip"})):
                raise ValueError(f"receipt mismatch in {folder}/{field}/{key}")
            delta = (w["wrapper_prover_seconds"] / base["wrapper_prover_seconds"] - 1) * 100
            out.writerow([folder.name, field, data["threads"], key, *(w[s] for s in stages),
                          f"{delta:.2f}", v["independent_verifier_seconds"], v["setup_seconds"],
                          True, record["binary_sha256"]])
