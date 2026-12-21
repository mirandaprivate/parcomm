"""Check historical multipoint Jolt/Dory logs against a ParComm v10 timing CSV.

Supply the four run records and their original logs. This script checks recorded
verification results and timing consistency without generating or replaying proofs.
See the adjacent README for input formats and differences between the workloads.
"""

import argparse
import csv
import math
import re
from pathlib import Path

# Mode, matrix count, max_vars, historical paper seconds, original proof bytes.
# Compute changes from each original log, including the 8b8 case.
CASES = {
    "8b8": ("u8b", 224, 26, 106.38, 43473),
    "8b16": ("u16b", 226, 29, 204.87, 48916),
    "70b8": ("u8b", 560, 28, 1131.41, 56949),
    "70b16": ("u16b", 562, 30, 1751.97, 59735),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(lines, prefix, pattern):
    hits = [line for line in lines if line.startswith(prefix)]
    require(len(hits) == 1, f"expected one {prefix!r} line, found {len(hits)}")
    match = re.fullmatch(pattern, hits[0])
    require(match, f"unexpected {prefix!r} format: {hits[0]!r}")
    return match.groups()


def read_log(path):
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    return [" ".join(line.split()) for line in lines if line.strip()]


def parse_summary(lines, count):
    (summary,) = unique(lines, "summary ", r"summary (.+)")
    tokens = summary.split()
    fields = dict(token.split("=", 1) for token in tokens)
    durations = ("load", "commit", "eval", "open", "verify", "wall")
    sizes = (
        "commitment_bytes",
        "proof_bytes",
        "reduction_bytes",
        "dory_proof_bytes",
        "peak_rss_bytes",
    )
    require(
        len(tokens) == len(fields) and fields.keys() == set(durations + sizes),
        "missing, duplicate or unexpected multipoint summary field",
    )
    require(
        all(re.fullmatch(r"\d+\.\d{3}s", fields[k]) for k in durations)
        and all(re.fullmatch(r"[1-9]\d*", fields[k]) for k in sizes),
        "malformed multipoint summary value",
    )
    values = {k: float(fields[k][:-1]) for k in durations}
    values.update({k: int(fields[k]) for k in sizes})
    require(
        all(math.isfinite(values[k]) for k in durations)
        and all(values[k] > 0 for k in ("commit", "open", "verify"))
        and values["wall"] + 0.004 >= sum(values[k] for k in durations if k != "wall"),
        "inconsistent summary timings",
    )
    require(
        values["commitment_bytes"] == count * 384
        and values["proof_bytes"] >= values["reduction_bytes"] + values["dory_proof_bytes"],
        "inconsistent summary sizes",
    )
    return values


def parse_jolt(folder, case):
    """Validate the 64-thread multipoint record and its GNU time report."""
    mode, count, max_vars, paper, original_bytes = CASES[case]
    old = parse_summary(read_log(folder / "original" / f"{case}.log"), count)
    require(old["proof_bytes"] == original_bytes, "wrong original multipoint proof size")
    historical = round(old["commit"] + old["open"], 3)
    lines = read_log(folder / f"{case}.log")
    timing = (folder / f"{case}.time").read_text(encoding="utf-8").splitlines()
    timing = [line.strip() for line in timing]
    (status,) = unique(timing, "Exit status:", r"Exit status:\s+(\d+)")
    require(status == "0", f"process exited with status {status}")
    (gnu_kib,) = unique(
        timing,
        "Maximum resident set size",
        r"Maximum resident set size \(kbytes\):\s+(\d+)",
    )
    require(int(gnu_kib) > 0, "missing GNU peak RSS")
    header = unique(
        lines,
        "batch_llama_safetensors:",
        r"batch_llama_safetensors: dir=.+ mode=(\w+) matrices=(\d+) "
        r"max_vars=(\d+) .+ threads=(\d+) rayon=(\d+)",
    )
    require(
        header == (mode, str(count), str(max_vars), "64", "64"),
        f"unexpected model or threads: {header}",
    )

    def seconds(label):
        (value,) = unique(lines, label, re.escape(label) + r"\s+(\d+\.\d{3})s")
        return float(value)

    load = seconds("load+pad in memory")
    setup = seconds("setup")
    evaluate = seconds("evaluate distinct pts")
    verify = seconds("multipoint verify")
    opening = seconds("multipoint reduce+open")
    commit, matrices = unique(
        lines, "batch commit", r"batch commit\s+(\d+\.\d{3})s\s+\((\d+) matrices\)"
    )
    require(int(matrices) == count, "wrong batch size")
    commit = float(commit)
    size, kib, per_commit = unique(
        lines,
        "commitment size",
        r"commitment size\s+(\d+) bytes\s+\((\d+\.\d+) KiB, (\d+) B/commitment\)",
    )
    proof, proof_kib, reduction, dory = unique(
        lines,
        "proof size",
        r"proof size (\d+) bytes \((\d+\.\d+) KiB; reduction=(\d+) B, dory=(\d+) B\)",
    )
    gib, rss = unique(lines, "peak RSS", r"peak RSS\s+(\d+\.\d+) GiB\s+\((\d+) bytes\)")
    require(
        int(size) == count * int(per_commit) > 0 and kib == f"{int(size) / 1024:.2f}",
        "inconsistent commitment size",
    )
    require(
        int(proof) > 0 and proof_kib == f"{int(proof) / 1024:.2f}",
        "inconsistent proof size",
    )
    require(int(rss) > 0 and gib == f"{int(rss) / 2**30:.3f}", "inconsistent peak RSS")

    summary = parse_summary(lines, count)
    require(
        lines[-1].startswith("summary ") and not any("panicked" in s for s in lines + timing),
        "missing successful completion",
    )
    wall = summary["wall"]
    require(
        summary
        == {
            "load": load,
            "commit": commit,
            "commitment_bytes": int(size),
            "wall": wall,
            "eval": evaluate,
            "open": opening,
            "proof_bytes": int(proof),
            "reduction_bytes": int(reduction),
            "dory_proof_bytes": int(dory),
            "verify": verify,
            "peak_rss_bytes": int(rss),
        },
        "summary does not match phase records",
    )
    require(
        wall + 0.004 >= load + setup + evaluate + commit + opening + verify,
        "inconsistent phase timings",
    )
    total = round(commit + opening, 3)
    return {
        "case": case,
        "jolt_verified": True,
        "mode": mode,
        "matrices": count,
        "max_vars": max_vars,
        "rayon_threads": 64,
        "jolt_commit_s": commit,
        "jolt_open_s": opening,
        "jolt_total_prover_s": total,
        "jolt_setup_s": setup,
        "jolt_evaluate_s": evaluate,
        "jolt_load_s": load,
        "jolt_wall_s": wall,
        "jolt_commitment_KiB": int(size) / 1024,
        "jolt_proof_KiB": int(proof) / 1024,
        "jolt_reduction_bytes": int(reduction),
        "jolt_dory_proof_bytes": int(dory),
        "jolt_verify_s": verify,
        "jolt_peak_RSS_GiB": int(rss) / 2**30,
        "jolt_gnu_peak_RSS_GiB": int(gnu_kib) / 2**20,
        "historical_jolt_commit_s": old["commit"],
        "historical_jolt_open_s": old["open"],
        "historical_jolt_total_s": historical,
        "paper_jolt_total_s": paper,
        "historical_jolt_proof_KiB": old["proof_bytes"] / 1024,
        "historical_jolt_verify_s": old["verify"],
        "historical_jolt_peak_RSS_GiB": old["peak_rss_bytes"] / 2**30,
        "jolt_change_s": round(total - historical, 3),
        "jolt_change_pct": round(100 * (total / historical - 1), 4),
    }


def load_parcomm(path):
    """Read the four native-plus-wrapper timing rows for the historical v10 format."""
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        names = reader.fieldnames or []
        require(names and len(names) == len(set(names)), "bad ParComm CSV header")
        for row in reader:
            case = row["case"]
            require(
                case in CASES
                and case not in rows
                and row["verified"] == "True"
                and None not in row
                and None not in row.values(),
                f"bad ParComm row: {case}",
            )
            expected_field = "f65521-ext8" if CASES[case][0] == "u8b" else "koalabear-ext4"
            require(
                row["field"] == expected_field and row["switches"] == "2",
                f"{case} unexpected field or switching count",
            )
            values = {
                key: float(row[key])
                for key in (
                    "native_s",
                    "wrap_s",
                    "total_prover_s",
                    "proof_KiB",
                    "verifier_s",
                    "peak_RSS_GiB",
                    "prover_setup_s",
                    "verifier_setup_s",
                )
            }
            require(
                all(math.isfinite(x) and x > 0 for x in values.values())
                and math.isclose(
                    values["native_s"] + values["wrap_s"],
                    values["total_prover_s"],
                    abs_tol=1e-6,
                ),
                f"{case} inconsistent ParComm totals",
            )
            rows[case] = {"parcomm_" + k: v for k, v in values.items()}
    require(rows.keys() == CASES.keys(), "expected all four ParComm cases")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="run directory or its records subdirectory")
    parser.add_argument(
        "parcomm_csv",
        type=Path,
        help="historical v10 timing CSV with four verified cases",
    )
    args = parser.parse_args()
    try:
        folder = args.folder.resolve()
        records = folder if folder.name == "records" else folder / "records"
        parcomm = load_parcomm(args.parcomm_csv)
        rows = []
        for case in CASES:
            try:
                row = parse_jolt(records, case)
            except ValueError as exc:
                raise ValueError(f"{case}: {exc}") from exc
            row.update(parcomm[case])
            row["jolt_over_parcomm_total"] = round(
                row["jolt_total_prover_s"] / row["parcomm_total_prover_s"], 6
            )
            rows.append(row)
        output = records.parent / "comparison.csv"
        with output.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"4/4 Jolt logs report successful in-process verification. Saved {output}")
        print("Positive Jolt change means slower than the archived run.")
        for row in rows:
            print(
                f"{row['case']} Jolt {row['jolt_total_prover_s']:.3f} s "
                f"({row['jolt_change_pct']:+.2f}% vs {row['historical_jolt_total_s']:.3f} s archived, "
                f"{row['paper_jolt_total_s']:.2f} s historical reference), ParComm v10 {row['parcomm_total_prover_s']:.3f} s, "
                f"ratio {row['jolt_over_parcomm_total']:.3f}x"
            )
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
