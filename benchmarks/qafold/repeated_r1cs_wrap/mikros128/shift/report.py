#!/usr/bin/env python3
"""Audit the two profiled v10 builds and add the shift breakdown to the v10 report."""
import argparse
import csv
from pathlib import Path
import sys

from compare import BACKEND, INTMUL, REL, POLICIES, VARIANTS, WIRE, check
from implicit import report as base

IOP = ("iop_commit_s", "iop_intmul_s", "iop_binmul_s", "iop_bitand_s", "shift_total_s")
SHIFT = ("shift_g_s", "shift_monster_s")
STORAGE = ("shift_key_bytes", "shift_logical_refs")


def audit(folder, runner):
    # Reuse the full v10 proof, workload, independent and cross-verification audit.
    builds = set(base.read(folder / "binaries.json"))
    variants = next((pair for pair in (VARIANTS, POLICIES, INTMUL, ("implicit", "shift"))
                     if builds == set(pair)), None)
    check(variants is not None, "unknown v10 comparison")
    previous = base.VARIANTS
    try:
        base.VARIANTS = variants
        rows = base.audit(folder, runner)
    finally:
        base.VARIANTS = previous
    signatures = {}
    for i, field in enumerate(runner.FIELDS):
        native = base.read(folder / f"{field}-native.json")
        check(native["order"] == list(variants[::1 if i % 2 == 0 else -1]), "wrong measurement order")
    for row in rows:
        field, variant = row["field"], row["variant"]
        p = base.read(folder / f"{field}-{variant}.json")["wrapper"]["profile"]
        base.timings(p, *("native_" + k for k in IOP + SHIFT))
        row.update({k: p["native_" + k] for k in IOP + SHIFT + STORAGE})
        check(all(type(row[k]) is int and row[k] >= 0 for k in STORAGE)
              and row["shift_logical_refs"] > 0 and row["shift_total_s"] > 0, "bad shift metrics")
        check(row["template_rows"] > 0 and row["instances"] > 0, "no templates")
        signature = (row["template_rows"], row["instances"], row["shift_logical_refs"])
        check(signature == signatures.setdefault(field, signature), "inconsistent template workload")
        # Nested stages are diagnostics. Never add these times to the online totals.
        shift_rest = row["shift_total_s"] - sum(row[k] for k in SHIFT)
        iop_rest = row["reduction_s"] - sum(row[k] for k in IOP)
        check(min(shift_rest, iop_rest) >= -1e-5, "overlapping or inconsistent clocks")
        row["shift_other_s"] = max(0, shift_rest)
        row["iop_other_s"] = max(0, iop_rest)
        if variants == INTMUL:
            names = ("fixed", "variable", "phase1", "phase3", "fixed_check", "regather",
                     "lookup", "fold", "final_check")
            keys = [f"imul_{name}_s" for name in names]
            base.timings(p, *("native_" + key for key in keys))
            row.update({key: p["native_" + key] for key in keys})
            other = row["iop_intmul_s"] - sum(row[key] for key in keys)
            check(other >= -1e-5, "overlapping IntMul clocks")
            row.update(imul_rows=p["single_imul"], imul_other_s=max(0, other))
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
    path = args.output / "summary.csv"
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(path)


if __name__ == "__main__":
    main()
