"""Validate the synthetic IntMul logs before summarizing kernel timings."""
import argparse
import csv
import math
from pathlib import Path

STAGES = ("fixed", "variable", "phase1", "phase3", "fixed_check", "regather",
          "lookup", "fold", "final_check")
CASES = {(n, w, zero) for n, zero in [(3, True), (3, False), (5, False),
                                       (32, False), (65, False), (4099, False)]
         for w in (1, 2, 4)}


def parse(log, compare):
    cases = {}
    for line in log.read_text().splitlines():
        if not line.startswith("n="):
            continue
        kv = dict(pair.split("=", 1) for pair in line.split())
        case = (int(kv["n"]), int(kv["width"]), kv["zero"] == "true")
        if (case in cases or kv["verified"] != "true" or kv["compared"] != str(compare).lower()
                or kv["zero"] not in ("true", "false")):
            raise ValueError(f"invalid check in {log}")
        cases[case] = float(kv["proof_s"])
    return cases


def audit(work, name, variant):
    compare = name != "baseline"
    data = work / f"{name}-trace.log"
    checks = parse(work / f"{name}-diff.log", compare)
    if checks.keys() != CASES:
        raise ValueError("incomplete small-case coverage")
    single = parse(data, compare)
    if len(single) != 1:
        raise ValueError("expected one kernel trial")
    (count, width, zero), elapsed = single.popitem()
    status, rss = map(int, (work / f"{name}.rss").read_text().split())
    if (count != 1000003 or width not in (1, 2, 4) or zero or status or rss <= 0
            or not math.isfinite(elapsed) or elapsed <= 0):
        raise ValueError(f"invalid benchmark in {data}")
    timings = {}
    for line in data.read_text().splitlines():
        if line.startswith("native_imul_"):
            key, value = line.removeprefix("native_imul_").split("=")
            if key in timings or not math.isfinite(float(value)) or float(value) < 0:
                raise ValueError(f"invalid timer in {data}")
            timings[key] = float(value)
    if set(timings) != {k + "_s" for k in STAGES} or sum(timings.values()) > elapsed + 1e-5:
        raise ValueError(f"inconsistent timing in {data}")
    return dict(variant=variant, rows=count, width=width, proof_s=elapsed,
                peak_RSS_GiB=rss / (1 << 20), **timings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--intermediate", action="store_true",
                        help="include the pre-fusion prototype when its logs are available")
    args = parser.parse_args()
    rows = [audit(args.work, "baseline", "prefix")]
    if args.intermediate:
        rows.append(audit(args.work, "optimized", "before_fused_write"))
    rows.append(audit(args.work, "fused", "intmul"))
    if len({row["width"] for row in rows}) != 1:
        raise ValueError("different packed widths")
    with (args.work / "kernel.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
