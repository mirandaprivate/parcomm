#!/usr/bin/env python3
"""Audit the v7-v10 comparison. Optionally size operation templates on v7 model schedules."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys


HERE = Path(__file__).resolve().parent
REL = Path("benchmarks/qafold/repeated_r1cs_wrap")
FIELDS = {"f65521-ext8": (65521, 8), "koalabear-ext4": (2130706433, 4)}


def check(value, reason):
    if not value:
        raise ValueError(reason)


def table(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_json(path):
    return json.loads(path.read_bytes())


def audit(folder, runner):
    rows = []
    for field, (_, degree) in FIELDS.items():
        label = field + "-v10"
        check(read_json(folder / (label + "-rejections.json")) ==
              ["wrong_protocol", "corruption", "value_digest", "shape_digest", "point_digest"],
              "missing negative test")
        first = None
        for version in (7, 10):
            name = f"{field}-v{version}"
            public = folder/name
            record = read_json(folder/(name+".json"))
            data, verifier = record["wrapper"], record["verifier"]
            proof = public/"proof.bin"
            check(proof.stat().st_size == data["proof_bytes"] == verifier["proof_bytes"]
                  and runner.proof_hash(proof) == record["sha256"], "modified proof")
            for phase, threads in [(data, 4), (verifier, 1)]:
                check(phase["backend"] == runner.BACKENDS[version] and phase["threads"] == threads
                      and phase["zk"] is True and phase["verified"] is True, "incorrect run")
                runner.check_fri_policy(phase)
            check(set(p.name for p in public.iterdir()) ==
                  {"zk-commitment.json", "zk-claims.json", "proof.bin"}, "unknown output")
            statements = tuple((public/file).read_bytes() for file in ("zk-commitment.json", "zk-claims.json"))
            runner.check_frame(proof, statements, version)
            check(record["tree_cache_mib"] == 256 and data["decide_levels"] == 2
                  and record["shared_native"]["merged_switches"] == 2, "wrong policy")
            for_measurement = (statements, record["shared_native"], data["blake3_compressions"],
                               data["extension_products"], data["dot_blocks"], data["opening_queries_and_rows"])
            if version == 7:
                first = for_measurement
                baseline = data
            else:
                check(first == for_measurement, "input mismatch")
                cap = record["capacity"]
                check(baseline["modular_sums"] - data["modular_sums"] ==
                      10 * cap["slots"] * cap["dimension_log"] * (degree-1), "unexpected additions")
                check(data["physical_port_words"] == 0 and data["control_shards"] == 1,
                      "direct circuit expected")
            t = data["wrapper_prover_seconds"]
            p = data["profile"]
            native = p["native_iop_s"] if version == 10 else p["masked_m4_and_links_s"]
            joint = p["spartan_and_joint_pcs_s"]
            check(math.isclose(t, data["witness_seconds"] + data["zk_prover_seconds"], abs_tol=1e-6)
                  and t >= native + joint - 1e-4, "bad timing")
            rows.append(dict(field=field, version=version, wrap_s=t, speedup=round(baseline["wrapper_prover_seconds"]/t, 4),
                proof_KiB=data["proof_bytes"]/1024, verify_s=verifier["independent_verifier_seconds"],
                wrap_peak_GiB=data["peak_rss_kib"]/2**20, verifier_peak_GiB=verifier["peak_rss_kib"]/2**20,
                wrap_setup_s=data["circuit_setup_seconds"]+data["zk_setup_seconds"],
                verifier_setup_s=verifier["circuit_setup_seconds"]+verifier["zk_setup_seconds"],
                witness_s=data["witness_seconds"], reduction_s=native, spartan_joint_pcs_s=joint,
                padded_mul=p["outer_mul"], native_private_words=p.get("single_private_words", ""),
                hashes=data["blake3_compressions"], products=data["extension_products"],
                sums=data["modular_sums"], dots=data["dot_blocks"], proof_sha256=record["sha256"]))
    return rows


def size_models(tree, log, audit_dir):
    cs = (tree/"binius/crates/core/src/constraint_system/system.rs").read_text()
    limit = 1 << int(re.search(r"MAX_VALUES_PER_SEGMENT: usize = 1 << (\d+);", cs)[1])
    widths = {int(p): [int(n) for n in nums] for p, *nums in re.findall(
        r"TEMPLATE_WORDS (\d+) (\d+) (\d+) (\d+) (\d+)", log)}
    check(set(widths) == {65521, 2130706433}, "missing compiled template dimensions")
    path = audit_dir/"packing.csv"
    check(hashlib.sha256(path.read_bytes()).hexdigest() in (audit_dir/"checksums.sha256").read_text(),
          "unexpected v7 packing data")
    rows = []
    with path.open() as stream:
        for row in csv.DictReader(stream):
            case = row["case"]
            modulus = 65521 if case.endswith("b8") else 2130706433
            # Exclude even the entire sum template and control. The v8 change removes
            # additions, so this lower bound needs no model-specific sum estimate.
            hashes, products, dots = (int(row[k]) for k in ("blake3_compressions", "extension_products", "dot_blocks"))
            h, mul, _, dot = widths[modulus]
            minimum = ((hashes + 1)//2) * h + products * mul + dots * dot
            rows.append(dict(case=case, modulus=modulus, v7_hashes=hashes, v7_products=products, v7_dots=dots,
                             words_per_hash_pair=h, words_per_product=mul, words_per_dot=dot,
                             private_words_lower_bound=minimum, segment_limit=limit,
                             bound_over_limit=round(minimum/limit, 4), v7_proof_sha256=row["proof_sha256"]))
    check({r["case"] for r in rows} == {"8b8", "8b16", "70b8", "70b16"}, "missing v7 reference")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tree", type=Path)
    ap.add_argument("results", type=Path)
    ap.add_argument("tests", type=Path)
    ap.add_argument("--v7-audit", type=Path)
    opts = ap.parse_args()
    sys.path.insert(0, str(opts.tree.resolve()/REL))
    import run_outer as runner
    log = opts.tests.read_text()
    check(re.search(r"test result: ok\. \d+ passed; 0 failed", log), "failed tests")
    rows = audit(opts.results, runner)
    table(opts.results/"summary.csv", rows)
    if opts.v7_audit:
        table(opts.results/"capacity.csv", size_models(opts.tree, log, opts.v7_audit))
    for row in rows:
        print(row["field"], row["version"], row["wrap_s"], row["speedup"])


if __name__ == "__main__":
    main()
