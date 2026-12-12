"""Count circuit operations from public geometry. No wall times are predicted.

Applies to v1 hidden collections with 128 interleaved columns throughout,
as used in the 4 model experiments. Compare against actual v3/v4 profiles
on small shapes with check_variants(). Only padded_operation_elements includes
power-of-two table padding. That estimate excludes the private control circuit.
"""
import argparse
import json
from pathlib import Path


def workload(profile, slots, dimension_log, logical_log, degree):
    """Count the operations that change relative to the v1 wrapper."""
    rounds = profile["opening_queries_and_rows"]
    if not rounds or any(not 0 < n <= rows for n, rows in rounds):
        raise ValueError("invalid query counts")
    # model_opening: Freivalds claim and a row per query. Decide adds
    # a setup row in later rounds, then a carry starting in round three.
    queries = [n for n, _ in rounds]
    dot128 = len(rounds) + sum(queries) + sum(queries[2:])
    dot256 = sum(queries[1:])
    for level, (n, rows) in enumerate(rounds):
        selectors = 1 + int(level > 0) * (1 + int(n < rows))
        dot128 += selectors * int(n == 128)
        dot256 += selectors * int(n == 256)
    terms = 128 * dot128 + 256 * dot256
    blocks = terms // 16
    # Each dot with t terms used t extension additions from zero.
    # A dot with k blocks now needs k - 1 additions.
    sums_saved = degree * (terms - blocks + dot128 + dot256)
    # hidden_query: one column and four shifted row axes per slot.
    # Each axis now uses 4D products instead of 20D. Row/column
    # starts cost four products per slot. For each of the two offset
    # vectors, singleton entries and the identity in a window are free.
    whole, tail = divmod(logical_log, 4)
    windows = whole + int(tail > 0)
    init = 2 * (11 * whole + 2**tail - 1 - tail)
    per_slot = 80 * dimension_log + 28 + 32 * (logical_log - windows)
    eliminated = slots * per_slot - init
    total = profile["extension_products"]
    result = {
        "v1_products": total,
        "dot_terms": terms,
        "dot_blocks": blocks,
        "v3_single_products": total - terms,
        "v3_modular_sums": profile["modular_sums"] - sums_saved,
        "v4_eliminated_products": eliminated,
        "v4_single_products": total - terms - eliminated,
        "v4_products_including_dot_terms": total - eliminated,
        "v4_modular_sums": profile["modular_sums"] - sums_saved
                           - degree * slots * (45 * dimension_log + 5),
    }
    if min(result.values()) < 0:
        raise ValueError("inconsistent profile or unsupported geometry")
    return result


def check_variants(variants, slots, dimension_log, logical_log, degree):
    estimates = workload(variants["baseline"]["wrapper"], slots, dimension_log, logical_log, degree)
    for version, key in (("v3", "dots"), ("v4", "shared")):
        if key not in variants:
            continue
        actual = variants[key]["wrapper"]
        for op, count in (("dot_blocks", "dot_blocks"),
                          ("extension_products", version + "_single_products"),
                          ("modular_sums", version + "_modular_sums")):
            if estimates[count] != actual[op]:
                raise ValueError(f"{version} {op} expected {estimates[count]}, got {actual[op]}")
    return estimates


def padded_rows(count, log_batch):
    """Each M4 table pads its final batch separately, to at least two rows."""
    full, tail = divmod(count, 1 << log_batch)
    return (full << log_batch) + (1 << max(1, (tail - 1).bit_length()) if tail else 0)


def operation_tables(profile, estimates, variants):
    """Scale the measured template widths by the public model schedule.

    This covers only the four repeated operations, excluding control shards,
    query blinding, encoding and all other allocations. Units are field elements.
    """
    result = {}
    for name, version in (("projected", 5), ("paired", 6), ("grouped", 7)):
        if name not in variants:
            continue
        record = variants[name]
        w = record["wrapper"]
        if (record["verified"] is not True or w["backend"] != f"parcomm-matrix-outer-v{version}"
                or w["batch_logs"] != [14, 14, 16]):
            raise ValueError("expected a verified comparison with the standard batch sizes")
        padded = {}
        for table, counter, count, limit in (
                ("hash_batches", "blake2s_compressions", profile["blake2s_compressions"], 14),
                ("product_batches", "extension_products", estimates["v4_single_products"], 14),
                ("sum_batches", "modular_sums", estimates["v4_modular_sums"], 16),
                ("dot_batches", "dot_blocks", estimates["dot_blocks"], 10)):
            sample = w[counter]
            if table == "hash_batches" and version >= 6:
                sample, count = (2 * ((n + 3) // 4) for n in (sample, count))
            if not sample:
                raise ValueError("comparison must cover every operation")
            width, remainder = divmod(w["traces"][table]["padded"], padded_rows(sample, limit))
            if remainder or width <= 0 or width & (width - 1):
                raise ValueError("inconsistent M4 template width")
            padded[table] = padded_rows(count, limit) * width
        result[f"v{version}"] = dict(total=sum(padded.values()), **padded)
    if not result:
        raise ValueError("comparison has no projected outer proofs")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path, help="audited server v1 results")
    parser.add_argument("--comparison", type=Path,
                        help="profile_variants.py summary for estimating padded operation tables")
    parser.add_argument("--capacities", type=Path,
                        default=Path(__file__).with_name("model-capacities.json"))
    args = parser.parse_args()
    audit = json.loads(args.audit.read_bytes())
    capacities = json.loads(args.capacities.read_bytes())
    if args.comparison:
        data = json.loads(args.comparison.read_bytes())
        templates = {case["field"]: case["variants"] for case in data["cases"]}
        if len(data["cases"]) != 2 or set(templates) != {"f65521-ext8", "koalabear-ext4"}:
            raise ValueError("expected one comparison per inner field")
    if audit["all_verified"] is not True or audit["errors"]:
        raise ValueError("requires an accepted v1 run")
    results = {}
    for case in audit["cases"]:
        label = case["case"]
        cap = capacities[label]
        profile = case["outer_profile"]
        if (case["status"] != "verified" or case["backend"] != "parcomm-matrix-outer-v1"
                or label in results
                or profile.get("dot_blocks", 0) or profile.get("dot_batches", 0)):
            raise ValueError("expected one verified record per model")
        results[label] = workload(profile, cap["slots"], cap["dimension_log"], cap["logical_log"],
                                  {"8b8": 8, "8b16": 4, "70b8": 8, "70b16": 4}[label])
        if args.comparison:
            field = "f65521-ext8" if label.endswith("b8") else "koalabear-ext4"
            results[label]["padded_operation_elements"] = operation_tables(
                profile, results[label], templates[field])
    if results.keys() != capacities.keys():
        raise ValueError("incomplete model set")
    print(json.dumps({"scope": "static counts only, 128 columns", "cases": results}, indent=2))


if __name__ == "__main__":
    main()
