#!/usr/bin/env python3
"""Compute circuit counts from measurements. This script never predicts seconds."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re

CASES = ("8b8", "8b16", "70b8", "70b16")
FIELDS = {"f65521-ext8": (65521, 8), "koalabear-ext4": (2130706433, 4)}
METRICS = ("private_words", "zero", "and", "imul", "bmul")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(p):
    return json.loads(p.read_bytes())


def save(p, rows):
    with p.open("w", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def power(n):
    return (n - 1).bit_length()


def profile(log):
    s = log.read_text(encoding="utf8")
    check("test result: ok." in s and " 0 failed;" in s, "missing tests")
    costs, counts = {}, {}
    for line in re.findall(r"TEMPLATE_COST,([0-9,]+)", s):
        v, p, terms, *row = map(int, line.split(","))
        check(len(row) == 5 and (v, p, terms) not in costs, "template records")
        costs[v, p, terms] = dict(zip(METRICS, row))
    for line in re.findall(r"QUERY_COST,([0-9,]+)", s):
        v, p, n, k, m, d, products, dots, sums = map(int, line.split(","))
        check((v, p, n) not in counts, "duplicate query")
        counts[v, p, n] = (products, dots, sums)
        # Exact count for hidden_query::terminal_shared with four-interval axes.
        # Products of monomials within one 4-bit window share all non-singletons.
        windows = sum((1 << min(4, n-i))-min(4, n-i)-1 for i in range(0, n, 4))
        cols = 10 + 20*d + 32*(1 + (n+3)//4)
        expected = k-1+2*n+2*windows + m*cols
        if v == 12:
            expected -= (5*m-(d+1))*(d-1)
        check(products+16*dots == expected, f"unexpected query formula {v, p, n, expected, products, dots}")
    check(len(costs) == 8 and len(counts) == 16, "incomplete structural profile")
    return costs, counts


def bridge_profiles(log):
    """Validate measured, compiled projection gates at both widths."""
    text = log.read_text(encoding="utf8")
    seen, rows = {}, []
    for raw in re.findall(r"BRIDGE_COST,([0-9,]+)", text):
        p, n, sign, *profile = map(int, raw.split(","))
        key = p, n, sign
        check(key not in seen and len(profile) == len(METRICS), "invalid bridge profile")
        record = dict(zip(METRICS, profile))
        check(record["imul"] == 0, "unexpected integer multiplication")
        seen[key] = record
        rows.append(dict(p=p, inputs=n, mode="signed" if sign else "subset", **record))
    for p, _ in FIELDS.values():
        for n in (1, 65, 257, 1024, 2048, 4096):
            base, signed = (seen[p, n, sign] for sign in (0, 1))
            # Every bit in each limb loses one mask AND per 64-lane half.
            check(base["and"] - signed["and"] == 2 * n * p.bit_length(), "selector count")
    check(len(seen) == 24, "incomplete bridge profile")
    return rows


def estimate(costs, old, w, slots, p):
    new = old.copy()
    for key in METRICS:
        for n, calls in [(1, w["extension_products"]), (16, w["dot_blocks"])]:
            new[key] += calls*(costs[11, p, n][key]-costs[10, p, n][key])
    # 4 x 4 one-hot products per slot. Both opcodes emit two word wires.
    new["imul"] -= 16*slots
    new["bmul"] += 16*slots
    return new


def measurements(folder, old_v, costs, counts):
    result = []
    hashes = load(folder / "binaries.json")
    check(set(hashes) == {str(old_v), str(old_v + 1)}
          and all(re.fullmatch("[a-f0-9]{64}", s) for s in hashes.values())
          and len(set(hashes.values())) == 2, "binary pair")
    for field, (p, _) in FIELDS.items():
        first = None
        old = None
        for v in [old_v, old_v+1]:
            name = f"{field}-v{v}"
            r = load(folder / (name + ".json"))
            w, verify = r["wrapper"], r["verifier"]
            h = w["profile"]
            check(w["threads"] == 4 and verify["threads"] == 1 and r["tree_cache_mib"] == 256, name)
            check(r["shared_native"]["merged_switches"] == w["decide_levels"] == 2
                  and r["shared_native"]["verified"] and w["control_shards"] == 1
                  and w["physical_port_words"] == 0, name)
            for side in [w, verify]:
                check(side["verified"] and side["zk"] and side["backend"] == f"parcomm-single-packed-v{v}"
                      and side["fri_log_inverse_rate"] == 1 and side["fri_queries"] == 232 and side["outer_pcs"] == "masked-additive-fri-ghash128", name)
                check(all(side["profile"]["single_" + k] == h["single_" + k] for k in METRICS), name)
            root = folder / name
            raw = (root / "proof.bin").read_bytes()
            check(hashlib.sha256(raw).hexdigest() == r["sha256"]
                  and len(raw) == w["proof_bytes"] == verify["proof_bytes"]
                  and raw[:8] == f"PCB3V{v:03}".encode(), name)
            sig = [(root / "zk-commitment.json").read_bytes(), (root / "zk-claims.json").read_bytes(),
                 r["shared_native"], r["capacity"], w["opening_queries_and_rows"], w["blake3_compressions"]]
            size = r["capacity"]["logical_log"]
            check(size == (17 if folder.name in ("widepair", "sharedwide") else 14)
                  and r["capacity"]["slots"] == 8 and r["capacity"]["dimension_log"] == 9, name)
            check(first is None or first == sig, "different statements or operation schedule")
            first = sig
            slots = r["capacity"]["slots"]
            if old is None:
                old = w
            else:
                check(load(folder / (name + "-rejections.json")) ==
                      ["wrong_protocol", "corruption", "value_digest", "shape_digest", "point_digest"], name)
                if v == 11:
                    expected = estimate(costs, {k: old["profile"]["single_" + k] for k in METRICS}, old, slots, p)
                    check(expected == {k: h["single_" + k] for k in METRICS}, "v11 profile differs from model")
                else:
                    for k, before, after in zip(["extension_products", "dot_blocks", "modular_sums"],
                                               counts[11, p, size], counts[12, p, size]):
                        check(w[k]-old[k] == after-before, f"unexpected {k} delta")
            dur = w["wrapper_prover_seconds"]
            check(abs(dur-w["witness_seconds"]-w["zk_prover_seconds"])<1e-6, "timing")
            result.append(dict(
                pair=f"v{old_v}-v{old_v+1}", field=field, logical_log=size, version=v,
                wrap_s=dur, witness_s=w["witness_seconds"], zk_prover_s=w["zk_prover_seconds"],
                prover_setup_s=w["zk_setup_seconds"] + w["circuit_setup_seconds"],
                verifier_setup_s=verify["zk_setup_seconds"] + verify["circuit_setup_seconds"],
                independent_verifier_s=verify["independent_verifier_seconds"],
                proof_KiB=len(raw)/1024, wrap_peak_GiB=round(w["peak_rss_kib"]/2**20, 6),
                change_percent=round(100 * (dur/old["wrapper_prover_seconds"] - 1), 3),
                intmul_s=h["native_iop_intmul_s"], shift_s=h["native_shift_total_s"],
                products=w["extension_products"], dot_blocks=w["dot_blocks"],
                **{key: h["single_" + key] for key in METRICS},
                sha256=r["sha256"], binary_sha256=hashes[str(v)],
            ))
    return result


def project(baseline, costs, counts):
    structural, frontier = [], []
    for case in CASES:
        d = baseline / case
        w, cap, t = map(load, [d / "wrapper.json", d / "public/zk-commitment.json", d / "phase_totals.json"])
        check(w["backend"] == "parcomm-single-packed-v10" and w["verified"] and
              load(d / "verifier.json")["verified"] and cap["config"]["merged_switches"] == 2, case)
        p, degree = FIELDS[cap["field"]]
        n = cap["capacity"]["logical_log"]
        check(n == (34 if case.startswith("8b") else 37)
              and degree == (8 if case.endswith("b8") else 4), "model/field mismatch")
        cols = 1 << cap["config"]["interleave_log"]
        slots = cap["capacity"]["slots"]
        check(slots == 1 << (9 if n == 34 else 10) and cols == 128 and cap["capacity"]["dimension_log"] == 18
              and cap["config"]["packed_log"] == (4 if n == 34 else 6), "different public capacity")
        old = {k: t["single_" + k][0] for k in METRICS}
        new = estimate(costs, old, w, slots, p)
        for v, profile in [(10, old), (11, new)]:
            structural.append(dict(
                case=case, version=v, source="server" if v == 10 else "projected",
                **profile, private_log=power(profile["private_words"]),
                imul_log=power(profile["imul"]), and_log=power(profile["and"]),
            ))
        (q, rows), (u, _), (v, _) = w["opening_queries_and_rows"]
        # All three rows at a switch use the same index. H has 256 extension
        # symbols and W has 128. This is for a split that passes all such rows.
        limbs = (q+3*(u+v))*cols*degree
        # For this bit-sliced counter, every 3:2 compressor removes
        # one plane. A 2:2 half-adder cannot reduce the population.
        width = p.bit_length()
        planes = width + power(limbs) + 1
        compressors = 2 * (width * limbs - planes)
        check(rows == 1 << power(rows), "binary tree")
        # Current framing of the 2123-byte top leaf costs 34 data and
        # two parent compressions. A 91-byte mask leaf costs two. Each
        # 114-byte binary node costs two. No path sharing here.
        hashes = q*(36+2+4*power(rows))
        all_products = w["extension_products"]+16*w["dot_blocks"]
        before = counts[11, p, n][0]
        s, dots, _ = counts[12, p, n]
        after = s+16*dots
        frontier.append(dict(
            case=case, ext_products_with_dots=all_products,
            hidden_query_before=before, hidden_query_pct=round(100*before/all_products, 2),
            hidden_query_after=after, hidden_query_saved=before-after,
            bridge_leaf_limbs=limbs, bridge_dense_challenge_MiB=limbs*16/2**20,
            bridge_expected_selected_terms=64*limbs, toeplitz_seed_bytes=(limbs + 127 + 7)//8,
            signed_core_min_compressors=compressors, subset_extra_selector_ands=2*width*limbs,
            fresh_column_MiB=(rows//2)*16/2**20, fresh_row_ext_products=q*cols,
            two_top_compressions=hashes, full_compressions=w["blake3_compressions"],
            hidden_plus_rows_pct=round(100*(after + q*cols)/all_products, 2),
            mask_field_bits=round(degree*math.log2(p), 3),
        ))
    return structural, frontier


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work", type=Path, help="directory containing query.test and public paired outputs")
    ap.add_argument("destination", type=Path)
    ap.add_argument("--baseline", type=Path, help="v10 model evidence directory")
    a = ap.parse_args()
    costs, counts = profile(a.work / "query.test")
    rows = []
    for folder, version in [("finalpair", 10), ("widepair", 10), ("sharedpair", 11), ("sharedwide", 11)]:
        rows.extend(measurements(a.work / folder, version, costs, counts))
    bridge = bridge_profiles(a.work / "query.test")
    template = [dict(version=v, p=p, terms=n, **cost)
                for (v, p, n), cost in sorted(costs.items())]
    query = [dict(version=v, p=p, logical_log=n, products=x, dot_blocks=y, modular_sums=z)
             for (v, p, n), (x, y, z) in sorted(counts.items())]
    a.destination.mkdir(exist_ok=True, parents=True)
    save(a.destination / "local_pairs.csv", rows)
    save(a.destination / "bridge_profiles.csv", bridge)
    save(a.destination / "template_profiles.csv", template)
    save(a.destination / "hidden_query.csv", query)
    replay_path = a.work / "replays.jsonl"
    if replay_path.exists():
        receipts = [json.loads(line) for line in replay_path.read_bytes().splitlines()]
        proofs = {r["sha256"]: (r["field"], r["version"]) for r in rows}
        check(len(receipts) == len(proofs) == len(rows)
              and {x["proof_sha256"] for x in receipts} == set(proofs), "replay coverage")
        for x in receipts:
            check(x["verified"] and proofs[x["proof_sha256"]] == (x["field"], x["version"]),
                  "replayed wrong field or protocol")
        save(a.destination / "replay.csv", receipts)
    if a.baseline:
        tables = project(a.baseline, costs, counts)
        for name, table in zip(["model_projection", "protocol_costs"], tables):
            save(a.destination / (name + ".csv"), table)


if __name__ == "__main__":
    main()
