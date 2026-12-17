#!/usr/bin/env python3
"""Validate a matched v14/v15/v16 comparison and export only public metrics."""
import argparse
import hashlib
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared_query"))
from report import FIELDS, METRICS, check, load, save


def paired(folder):
    hashes = load(folder / "binaries.json")
    check(set(hashes) == {"14", "15", "16"} and len(set(hashes.values())) == 3, "binary versions")
    rows = []
    for field in FIELDS:
        for version, stream in [(14, False), (15, False), (15, True), (16, True)]:
            label = f"v{version}" + ("-stream" if stream and version == 15 else "")
            name = f"{field}-{label}"
            path = folder / name
            r = load(folder / (name + ".json"))
            cap, inner = r["capacity"], r["shared_native"]
            w, v = r["wrapper"], r["verifier"]
            h = w["profile"]
            check(cap["logical_log"] == 17 and cap["slots"] == 8 and cap["dimension_log"] == 9, name)
            check(r["field"] == field and w["threads"] == 4 and v["threads"] == 1, name)
            check(inner["verified"] and inner["merged_switches"] == w["decide_levels"] == 2, name)
            check(w["control_shards"] == 1 and w["physical_port_words"] == 0, name)
            check(h["native_oracles"] == 5 and h["native_rounds"] == 3, name)
            check(h["merkle_cache_limit_bytes"] == r["tree_cache_mib"] << 20 == 256 << 20, name)
            check(h.get("stream_mask", 0) == int(stream), "unexpected mask path")
            statements = [(path / f"zk-{k}.json").read_bytes() for k in ("commitment", "claims")]
            sig = [inner, cap, statements, w["opening_queries_and_rows"], w["blake3_compressions"],
                   w["dot_blocks"], w["extension_products"], w["modular_sums"], w["logical_port_words"]]
            raw = (path / "proof.bin").read_bytes()
            check(raw[:8] == f"PCB3V{version:03}".encode() and len(raw) == 48 + int.from_bytes(raw[40:48],"little"), name)
            check(hashlib.sha256(raw).hexdigest() == r["sha256"], name)
            suite = "blake3-256" if version >= 15 else "sha256"
            for side in (w, v):
                check(side["verified"] and side["zk"] and side["backend"] == f"parcomm-single-packed-v{version}"
                      and side["fri_log_inverse_rate"] == 1 and side["fri_queries"] == 232
                      and side["outer_pcs"] == "masked-additive-fri-ghash128" and side["proof_bytes"] == len(raw),
                      name)
                # Archived v14 predates these two receipt fields.
                default = "sha256" if version == 14 else None
                check(side.get("outer_merkle_hash", default) == side.get("outer_fiat_shamir", default) == suite, name)
                check(all(side["profile"]["single_" + k] == h["single_" + k] for k in METRICS), name)
            if version == 14:
                signature, base = sig, w
            check(sig == signature, f"mismatched private benchmark {name}")
            for k in METRICS:
                saved = 35 * ((w["blake3_compressions"] + 1) // 2) if version == 16 and k == "zero" else 0
                check(h["single_" + k] + saved == base["profile"]["single_" + k], (name,k))
            seconds = w["wrapper_prover_seconds"]
            check(abs(seconds - w["zk_prover_seconds"] - w["witness_seconds"]) < 1e-6, name)
            check(abs(v["independent_verifier_seconds"] - v["zk_verifier_seconds"] - v["input_seconds"]) < 1e-6, name)
            rows.append(dict(field=field, version=label, suite=suite, stream=int(stream),
                wrap_s=seconds, change_pct=round(100*(seconds/base["wrapper_prover_seconds"]-1), 3),
                witness_s=w["witness_seconds"], prove_s=w["zk_prover_seconds"],
                merkle_build_s=h["merkle_build_s"], merkle_rebuild_s=h["merkle_rebuild_s"],
                commit_s=h["native_iop_commit_s"], intmul_s=h["native_iop_intmul_s"],
                shift_s=h["native_shift_total_s"], bitand_s=h["native_iop_bitand_s"],
                spartan_joint_s=h["spartan_and_joint_pcs_s"],
                prover_setup_s=round(w["zk_setup_seconds"]+w["circuit_setup_seconds"], 9),
                verifier_setup_s=round(v["zk_setup_seconds"]+v["circuit_setup_seconds"], 9),
                independent_verifier_s=v["independent_verifier_seconds"], proof_kib=len(raw)/1024,
                wrap_peak_gib=round(w["peak_rss_kib"]/(1 << 20), 6),
                **{k: h["single_"+k] for k in METRICS}, proof_sha256=r["sha256"], binary_sha256=hashes[str(version)]))
        check(load(folder / (name + "-rejections.json")) ==
              ["wrong_protocol", "corruption", "value_digest", "shape_digest", "point_digest"], name)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    rows = paired(args.data)
    save(args.csv, rows)
    for row in rows:
        print(row["field"], row["version"], row["wrap_s"], row["change_pct"])
