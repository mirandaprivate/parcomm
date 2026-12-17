#!/usr/bin/env python3
"""Audit single/implicit interoperability and write one timing row per field and implementation."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys

from compare import (BACKEND, NEGATIVES, OPERATIONS, PROFILES, REL, VARIANTS, WIRE,
                     check, public_files, workload)


def read(path):
    return json.loads(path.read_bytes())


def timings(data, *keys):
    check(all(type(data[k]) in (int, float) and math.isfinite(data[k]) and data[k] >= 0
              for k in keys), "invalid time")


def phase(data, runner, size):
    runner.check_fri_policy(data)
    check(data["zk"] is True and data["verified"] is True and data["backend"] == BACKEND
          and data["proof_bytes"] == size and data["batch_logs"] == [0, 0, 0]
          and data["peak_rss_kib"] > 0, "unexpected proof or resource receipt")
    timings(data, "input_seconds", "circuit_setup_seconds", "zk_setup_seconds")
    p = data["profile"]
    check(all(type(p[k]) is int and p[k] >= 0 for k in PROFILES)
          and p["native_oracles"] == 5 and p["native_rounds"] == 3
          and p["single_imul"] > 0 and p["outer_mul"] > 0, "incorrect masked schedule")
    timings(p, "native_verifier_setup_s", "native_verify_s")
    return data["circuit_setup_seconds"] + data["zk_setup_seconds"]


def audit_run(runner, folder, field, variant, shared):
    name = f"{field}-{variant}"
    public = folder / name
    record = read(folder / f"{name}.json")
    check(record["field"] == field and record["variant"] == variant
          and record["tree_cache_mib"] == 256, "wrong implementation or cache")
    other = VARIANTS[1 - VARIANTS.index(variant)]
    check(read(folder / f"{name}-cross.json") == dict(verifier=other, verified=True,
          sha256=record["sha256"], rejected=list(NEGATIVES)), "missing cross-verification")
    statements = public_files(runner, public, record["sha256"])
    prior = json.loads(statements[0])
    check(prior["field"] == field and prior["config"]["merged_switches"] == 2
          and prior["capacity"] == shared["capacity"], "different native configuration")
    size = (public / "proof.bin").stat().st_size
    data, verifier = record["wrapper"], record["verifier"]
    setup = phase(data, runner, size)
    verify_setup = phase(verifier, runner, size)
    p, vp = data["profile"], verifier["profile"]
    check(data["threads"] > 0 and verifier["threads"] == 1
          and all(p[k] == vp[k] for k in PROFILES), "prover and verifier disagree")
    if variant == "implicit":
        check(p["single_template_rows"] > 0 and p["single_instances"] > 0,
              "missing implicit template counts")
    check(all(type(data[k]) is int and data[k] >= 0 for k in OPERATIONS[1:])
          and data["control_shards"] == 1 and data["physical_port_words"] == 0
          and data["decide_levels"] == len(data["opening_queries_and_rows"]) - 1 == 2
          and all(data[k] == 1 for k in ("hash_batches", "product_batches", "sum_batches"))
          and data["dot_batches"] == int(data["dot_blocks"] > 0), "invalid direct workload")
    degree = {"f65521-ext8": 8, "koalabear-ext4": 4}[field]
    words = (4 + 35 * data["blake3_compressions"] + 3 * degree * data["extension_products"]
             + 3 * data["modular_sums"] + (2 * runner.DOT_TERMS + 1) * degree * data["dot_blocks"])
    check(data["logical_port_words"] == words, "wrong direct port count")
    timings(data, "witness_seconds", "zk_prover_seconds", "wrapper_prover_seconds")
    timings(verifier, "independent_verifier_seconds", "zk_verifier_seconds",
            "verifier_including_compilation_seconds")
    timings(p, "native_prover_setup_s", "native_iop_s", "spartan_and_joint_pcs_s")
    wrap, verify = data["wrapper_prover_seconds"], verifier["independent_verifier_seconds"]
    check(wrap > 0 and verify > 0
          and math.isclose(wrap, data["witness_seconds"] + data["zk_prover_seconds"], abs_tol=1e-6)
          and math.isclose(verify, verifier["input_seconds"] + verifier["zk_verifier_seconds"], abs_tol=1e-6)
          and math.isclose(verify + verify_setup, verifier["verifier_including_compilation_seconds"],
                           abs_tol=1e-6), "inconsistent wall times")
    # Native stage timers nest inside Rust's setup/prove/verify measurements.
    # They are diagnostic breakdowns, never additional terms in the totals.
    check(p["native_iop_s"] + p["spartan_and_joint_pcs_s"] <= data["zk_prover_seconds"] + 1e-5
          and p["native_verifier_setup_s"] + p["native_prover_setup_s"] <= data["zk_setup_seconds"] + 1e-5
          and vp["native_verifier_setup_s"] <= verifier["zk_setup_seconds"] + 1e-5
          and vp["native_verify_s"] <= verifier["zk_verifier_seconds"] + 1e-5, "invalid stage timers")
    row = dict(
        field=field, variant=variant, threads=data["threads"], wrap_s=wrap,
        wrap_setup_s=setup, wrap_with_setup_s=wrap + setup, verify_s=verify,
        verifier_setup_s=verify_setup, verify_with_setup_s=verify + verify_setup,
        proof_bytes=size, proof_KiB=size / 1024, wrap_peak_GiB=data["peak_rss_kib"] / 2**20,
        verifier_peak_GiB=verifier["peak_rss_kib"] / 2**20,
        circuit_setup_s=data["circuit_setup_seconds"], zk_setup_s=data["zk_setup_seconds"],
        native_verifier_setup_s=p["native_verifier_setup_s"], native_prover_setup_s=p["native_prover_setup_s"],
        verifier_circuit_setup_s=verifier["circuit_setup_seconds"],
        verifier_zk_setup_s=verifier["zk_setup_seconds"], witness_s=data["witness_seconds"],
        reduction_s=p["native_iop_s"], spartan_joint_pcs_s=p["spartan_and_joint_pcs_s"],
        padded_mul=p["outer_mul"], native_private_words=p["single_private_words"],
        template_rows=p.get("single_template_rows", ""), instances=p.get("single_instances", ""),
        hashes=data["blake3_compressions"], products=data["extension_products"],
        sums=data["modular_sums"], dots=data["dot_blocks"], cross_verified_by=other,
        proof_sha256=record["sha256"])
    return row, (statements, workload(data), data["threads"])


def audit(folder, runner):
    binaries = read(folder / "binaries.json")
    check(set(binaries) == set(VARIANTS) and len(set(binaries.values())) == 2
          and all(re.fullmatch("[0-9a-f]{64}", h) for h in binaries.values()), "bad binary receipts")
    rows = []
    for field in runner.FIELDS:
        shared = read(folder / f"{field}-native.json")
        check(shared["field"] == field and shared["native"]["verified"] is True
              and shared["native"]["merged_switches"] == 2, "missing shared opening")
        first = None
        for variant in VARIANTS:
            row, signature = audit_run(runner, folder, field, variant, shared)
            if first is None:
                first, baseline = signature, row
            check(first == signature, "different statements, threads, operations, or proof geometry")
            for metric, ratio in (("wrap_s", "speedup"), ("wrap_with_setup_s", "with_setup_speedup"),
                                  ("verify_s", "verify_speedup"),
                                  ("verify_with_setup_s", "verify_with_setup_speedup")):
                row[ratio] = round(baseline[metric] / row[metric], 4)
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.tree.resolve(strict=True) / REL))
    import run_outer as runner

    check(runner.BACKENDS[WIRE] == BACKEND, "incompatible wire format")
    rows = audit(args.output, runner)
    summary = args.output / "summary.csv"
    with summary.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(summary)


if __name__ == "__main__":
    main()
