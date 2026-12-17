"""Compare audited v10 server CSVs. Positive saved seconds and percentages mean faster."""
import argparse
import csv
import math
from pathlib import Path
import re

# The v10 two-switch plans, in server run order.
PLANS = {
    "8b8": ("f65521-ext8", 10),
    "8b16": ("koalabear-ext4", 11),
    "70b8": ("f65521-ext8", 13),
    "70b16": ("koalabear-ext4", 14),
}
COUNTS = ("single_private_words", "native_shift_logical_refs")
GEOMETRY = ("input_sha256", "field", "switches", "terminal_log", "inner_KiB", "proof_KiB", *COUNTS)
TIMES = ("native_s", "native_iop_intmul_s", "wrap_s", "total_prover_s")
DETAIL = ("commit_s", "open_s", "zk_commit_s", "zk_bind_s", "witness_s", "zk_prove_s",
          "verifier_s", "prover_setup_s", "native_setup_s", "wrap_setup_s", "verifier_setup_s",
          "peak_RSS_GiB", "native_RSS_GiB", "wrap_RSS_GiB", "verifier_RSS_GiB", "wrapper_load1")
TOTALS = {
    "native_s": ("commit_s", "zk_commit_s", "zk_bind_s", "open_s"),
    "wrap_s": ("witness_s", "zk_prove_s"),
    "total_prover_s": ("native_s", "wrap_s"),
    "prover_setup_s": ("native_setup_s", "wrap_setup_s"),
    "wrap_setup_s": ("circuit_setup_s", "zk_setup_s"),
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load(path, partial=False):
    if path.is_dir():
        path = path / "wrap_timings.csv"
    rows = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        names = reader.fieldnames or []
        check(len(names) == len(set(names)) and {"case", "verified"} <= set(names),
              f"{path} has an invalid header")
        for row in reader:
            case = row["case"]
            where = f"{path} line {reader.line_num} ({case})"
            check(case in PLANS and case not in rows and row["verified"] == "True",
                  f"{where} unknown, duplicate or unverified case")
            check(None not in row and None not in row.values(), f"{where} malformed CSV row")
            check((row["field"], int(row["terminal_log"])) == PLANS[case] and int(row["switches"]) == 2,
                  f"{where} unexpected field or switching plan")
            for key in ("input_sha256", "proof_sha256"):
                check(re.fullmatch("[0-9a-f]{64}", row[key]), f"{where} invalid {key}")
            for key in COUNTS:
                row[key] = int(row[key])
                check(row[key] > 0, f"{where} invalid {key}")
            for key in (*TIMES, *DETAIL, "circuit_setup_s", "zk_setup_s", "inner_KiB", "proof_KiB"):
                row[key] = float(row[key])
                check(math.isfinite(row[key]) and row[key] >= 0, f"{where} invalid {key}")
            check(all(row[k] > 0 for k in (*TIMES, "verifier_s", "inner_KiB", "proof_KiB",
                                           "native_RSS_GiB", "wrap_RSS_GiB", "verifier_RSS_GiB")),
                  f"{where} zero time, size or RSS")
            for key, parts in TOTALS.items():
                check(math.isclose(row[key], sum(row[k] for k in parts), abs_tol=1e-6),
                      f"{where} inconsistent {key}")
            check(row["native_iop_intmul_s"] <= row["zk_prove_s"] + 1e-6,
                  f"{where} IntMul exceeds wrapper proving time")
            check(row["peak_RSS_GiB"] == max(row["native_RSS_GiB"], row["wrap_RSS_GiB"]),
                  f"{where} inconsistent prover peak")
            rows[case] = row
    check(partial or len(rows) == len(PLANS), f"{path} missing {sorted(PLANS.keys() - rows.keys())}")
    return rows


def compare(before, after, *, report_shift_drift=False):
    rows = []
    for case in PLANS:
        if case not in after:
            continue
        old, new = before[case], after[case]
        for key in GEOMETRY:
            if key == "native_shift_logical_refs" and report_shift_drift:
                continue
            check(old[key] == new[key], f"{case} unmatched {key}")
        refs = "native_shift_logical_refs"
        row = dict(case=case, verified=True, **{k: new[k] for k in GEOMETRY if k != refs},
                   before_shift_refs=old[refs], after_shift_refs=new[refs],
                   shift_refs_delta=new[refs] - old[refs])
        for key in TIMES:
            label = key.removesuffix("_s").removeprefix("native_iop_")
            saved = old[key] - new[key]
            row[f"{label}_before_s"] = old[key]
            row[f"{label}_after_s"] = new[key]
            row[f"{label}_saved_s"] = saved
            row[f"{label}_saved_pct"] = 100 * saved / old[key]
            row[f"{label}_speedup"] = old[key] / new[key]
        # IntMul is already included in wrap. Native and wrap alone partition total.
        for key in (*DETAIL, "proof_sha256"):
            row[f"before_{key}"] = old[key]
            row[f"after_{key}"] = new[key]
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path, help="baseline wrap_timings.csv or its directory")
    parser.add_argument("after", type=Path, help="optimized wrap_timings.csv or its directory")
    parser.add_argument("--partial", action="store_true", help="allow missing optimized cases")
    parser.add_argument("--report-shift-drift", action="store_true",
                        help="keep both counts and flag differences in shifted operand references")
    parser.add_argument("--output", type=Path, help="new CSV file, never overwrite")
    args = parser.parse_args()
    rows = compare(load(args.before), load(args.after, partial=args.partial),
                   report_shift_drift=args.report_shift_drift)
    pending = [key for key in PLANS if key not in {r["case"] for r in rows}]
    print(f"{len(rows)}/{len(PLANS)} verified pairs. Missing cases: {', '.join(pending) or 'none'}")
    if not rows:
        return
    if args.output:
        with args.output.open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print("Before -> after in seconds (positive savings mean faster). Setup excluded.")
    for row in rows:
        if row["shift_refs_delta"]:
            print(f"  {row['case']} shifted operand references differ by {row['shift_refs_delta']:+d}")
        print(row["case"], *(f"{k} {row[k+'_before_s']:.3f} -> {row[k+'_after_s']:.3f}"
                             f" ({row[k+'_saved_pct']:+.2f}%)"
                             for k in ("native", "intmul", "wrap", "total_prover")), sep=" | ")
        for tag in ("before", "after"):
            print(f"  {tag} | prover setup {row[tag+'_prover_setup_s']:.3f} s"
                  f" | verifier setup {row[tag+'_verifier_setup_s']:.3f} s"
                  f" | verify {row[tag+'_verifier_s']:.3f} s"
                  f" | proof {row['proof_KiB']:.2f} KiB | peak {row[tag+'_peak_RSS_GiB']:.2f} GiB"
                  f" | wrap peak {row[tag+'_wrap_RSS_GiB']:.2f} GiB")


if __name__ == "__main__":
    main()
