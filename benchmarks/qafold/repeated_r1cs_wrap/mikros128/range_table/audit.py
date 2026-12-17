#!/usr/bin/env python3
"""Audit locally paired proofs and optional public circuit profiles."""
import argparse
import hashlib
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared_query"))
from report import CASES, FIELDS, METRICS, check, estimate, load, power, save


def offset_savings(cap):
    log, slots = cap["logical_log"], cap["slots"]
    windows = (log + 3) // 4
    span = (slots.bit_length() - 1 + 9) // 4
    if windows <= span + 1:
        return 0
    # Two offset monomials for 16 tiles per slot. Two consecutive
    # suffixes for each point. No multiplication at the highest bit.
    return 32 * slots * (windows - 1 - span) - 4 * (log - 4 * span - 1)


def schedule(base, current, cap, v):
    saved = offset_savings(cap) if v == 14 else 0
    check(current["extension_products"] == base["extension_products"] - saved, "product count")
    for key in ("blake3_compressions", "dot_blocks", "modular_sums"):
        check(current[key] == base[key], key)
    return saved


def paired(folder, version, log):
    hashes = load(folder / "binaries.json")
    check(set(hashes) == {"11", str(version)} and len(set(hashes.values())) == 2, "binary pair")
    rows = []
    for field, (_, degree) in FIELDS.items():
        for v in [11, version]:
            name = f"{field}-v{v}"
            r = load(folder / (name + ".json"))
            cap, inner = r["capacity"], r["shared_native"]
            w, verifier = r["wrapper"], r["verifier"]
            check(cap["logical_log"] == log and cap["slots"] == 8 and cap["dimension_log"] == 9, name)
            check(w["threads"] == 4 and verifier["threads"] == 1 and r["tree_cache_mib"] == 256, name)
            check(inner["verified"] and inner["merged_switches"] == w["decide_levels"] == 2, name)
            check(w["control_shards"] == 1 and w["physical_port_words"] == 0, name)
            root = folder / name
            raw = (root / "proof.bin").read_bytes()
            check(hashlib.sha256(raw).hexdigest() == r["sha256"] and raw[:8] == f"PCB3V{v:03}".encode(), name)
            sig = [(root / x).read_bytes() for x in ("zk-commitment.json", "zk-claims.json")]
            sig.extend([inner, cap, w["opening_queries_and_rows"]])
            h = w["profile"]
            for side in [w, verifier]:
                check(side["verified"] and side["zk"] and side["backend"] == f"parcomm-single-packed-v{v}"
                      and side["fri_log_inverse_rate"] == 1 and side["fri_queries"] == 232
                      and side["outer_pcs"] == "masked-additive-fri-ghash128" and side["proof_bytes"] == len(raw),
                      name)
                check(all(side["profile"]["single_" + k] == h["single_" + k] for k in METRICS), name)
            if v == 11:
                first, old = sig, w
                saved = 0
            else:
                check(first == sig, f"unmatched inputs {name}")
                saved = schedule(old, w, cap, v)
                check(old["logical_port_words"] - w["logical_port_words"] == 3 * degree * saved, name)
                check(old["profile"]["single_imul"] - h["single_imul"] == (9 if degree == 8 else 11)*saved,
                      f"unexpected IMUL change {name}")
                check(0 < h["single_range_sources"] <= h["single_range_references"], name)
                check(load(folder / (name + "-rejections.json")) ==
                      ["wrong_protocol", "corruption", "value_digest", "shape_digest", "point_digest"], name)
            seconds = w["wrapper_prover_seconds"]
            check(abs(seconds-w["zk_prover_seconds"]-w["witness_seconds"]) < 1e-6, name)
            rows.append(dict(
                field=field, logical_log=log, version=v, wrap_s=seconds,
                change_pct=round(100*(seconds/old["wrapper_prover_seconds"]-1), 3),
                witness_s=w["witness_seconds"], prove_s=w["zk_prover_seconds"],
                commit_s=h["native_iop_commit_s"], intmul_s=h["native_iop_intmul_s"],
                shift_s=h["native_shift_total_s"], bitand_s=h["native_iop_bitand_s"],
                spartan_joint_s=h["spartan_and_joint_pcs_s"],
                prover_setup_s=w["zk_setup_seconds"]+w["circuit_setup_seconds"],
                verifier_setup_s=verifier["zk_setup_seconds"]+verifier["circuit_setup_seconds"],
                independent_verifier_s=verifier["independent_verifier_seconds"], proof_KiB=len(raw)/1024,
                wrap_peak_GiB=round(w["peak_rss_kib"]/2**20, 6), products=w["extension_products"],
                products_saved=saved, unique_sources=h.get("single_range_sources", ""),
                references=h.get("single_range_references", ""),
                **{key: h["single_" + key] for key in METRICS},
                proof_sha256=r["sha256"], binary_sha256=hashes[str(v)]))
    return rows


def project_models(reference, test_log):
    """Only forecast exact row deltas that are independent of wire deduplication."""
    costs, samples = {}, {}
    for row in re.findall(r"TEMPLATE_COST,([0-9,]+)", test_log):
        v, p, n, *cells = map(int, row.split(","))
        costs[v, p, n] = dict(zip(METRICS, cells, strict=True))
    check(len(costs) == 8, "v10/v11 comparison templates")
    for row in re.findall(r"OFFSET_COST,([0-9,]+)", test_log):
        p, log, slots, before, after, dots, sums = map(int, row.split(","))
        check(before - after == offset_savings(dict(logical_log=log, slots=slots)), "offset formula")
        samples[p, log, slots] = before - after
    check(len(samples) == 8, "missing query counters")
    rows = []
    for name in CASES:
        folder = reference / name
        w = load(folder / "wrapper.json")
        c = load(folder / "public/zk-commitment.json")
        t = load(folder / "phase_totals.json")
        cap = c["capacity"]
        p, d = FIELDS[c["field"]]
        log, slots = cap["logical_log"], cap["slots"]
        check(w["backend"] == "parcomm-single-packed-v10" and w["verified"]
              and load(folder / "verifier.json")["verified"] and c["config"]["merged_switches"] == 2,
              "unexpected model baseline")
        check(log == (34 if name.startswith("8b") else 37) and d == (8 if name.endswith("b8") else 4)
              and slots == (512 if log == 34 else 1024) and cap["dimension_log"] == 18
              and c["config"]["interleave_log"] == 7 and c["config"]["packed_log"] == (4 if log == 34 else 6),
              name)
        old = estimate(costs, {k: t["single_"+k][0] for k in METRICS}, w, slots, p)
        saved = offset_savings(cap)
        short, long = (samples[p, log, m] for m in (128, 256))
        check(short + (slots//128-1)*(long-short) == saved, name)
        unit = costs[11, p, 1]["imul"]
        check(unit == (9 if d == 8 else 11), "product template")
        imul = old["imul"] - unit * saved
        rows.append(dict(case=name, source="projected_from_v10_and_dispatch_counts", slots=slots, logical_log=log,
            v11_products=w["extension_products"], v14_products=w["extension_products"]-saved,
            products_saved=saved, dots=w["dot_blocks"], hashes=w["blake3_compressions"],
            v11_imul=old["imul"], v14_imul=imul, imul_change_pct=round(-100*unit*saved/old["imul"], 3),
            v11_imul_log=power(old["imul"]), v14_imul_log=power(imul)))
    return rows


def query_counts(text):
    check("1 passed; 0 failed" in text, "full capacity dispatch test")
    records = {}
    for row in re.findall(r"MODEL_QUERY,([0-9,]+)", text):
        p, log, slots, before, after, dots, sums = map(int, row.split(","))
        name = {(34, 512): "8b", (37, 1024): "70b"}[log, slots] + {65521: "8", 2130706433: "16"}[p]
        check(before - after == offset_savings(dict(logical_log=log, slots=slots)), name)
        check(name not in records, "duplicate capacity record")
        records[name] = dict(case=name, logical_log=log, slots=slots, field_modulus=p,
                             v11_query_products=before, v14_query_products=after, saved=before-after,
                             change_pct=round(100*(after/before-1), 3), dots=dots, modular_sums=sums)
    check(set(records) == set(CASES), "full capacity dispatch coverage")
    return [records[k] for k in CASES]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    test_log = (args.work / "suffix.test").read_text(encoding="utf8")
    check("test result: ok." in test_log and " 0 failed;" in test_log
          and "offset_suffix_preserves_terminal_query ... ok" in test_log
          and "no_cancellation_or_lost_high_carry ... ok" in test_log
          and "merged_guard_rejects_modulus_even_if_all_integer_sums_hold" in test_log
          and "offset_window_costs" in test_log, "test status")
    rows = paired(args.work / "range14", 13, 14) + paired(args.work / "suffix17", 14, 17)
    models = project_models(args.reference, test_log) if args.reference else []
    counts = args.work / "model-counts.test"
    queries = query_counts(counts.read_text(encoding="utf8")) if counts.exists() else []
    if queries and models:
        for query, row in zip(queries, models, strict=True):
            check(query["case"] == row["case"] and query["saved"] == row["products_saved"], row["case"])
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "pairs.csv", rows)
    if queries:
        save(args.output / "query_counts.csv", queries)
    if models:
        save(args.output / "model_projections.csv", models)
    for row in rows:
        print(row["field"], row["logical_log"], row["version"], row["wrap_s"], row["change_pct"])


if __name__ == "__main__":
    main()
