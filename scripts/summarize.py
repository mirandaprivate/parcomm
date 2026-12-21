#!/usr/bin/env python3
"""Rebuild the Section 6 and historical tables from public measurement records."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
REFERENCE = RESULTS / "reference"
CASES = {"8b8": "8B 8-bit", "8b16": "8B 16-bit", "70b8": "70B 8-bit", "70b16": "70B 16-bit"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def section6_rows():
    folder = REFERENCE / "section6"
    data = (folder / "measurements.json").read_bytes()
    checksum = (folder / "SHA256SUMS").read_text(encoding="ascii").split()
    require(
        checksum == [hashlib.sha256(data).hexdigest(), "measurements.json"],
        "Section 6 measurement checksum mismatch",
    )
    cases = json.loads(data)["cases"]
    require([pair["case"] for pair in cases] == list(CASES), "Unexpected Section 6 cases")

    for pair in cases:
        label = CASES[pair["case"]]
        require(pair["input_match"] is True, f"{label}: unmatched input streams")
        for backend in ("Jolt", "QAFold"):
            record = pair[backend.lower()]
            if backend == "Jolt":
                checks = ("shape_verified", "decoded_proof_verified")
                commit = record["commit_s"]
                opening = record["opening_s"]
                setup = record["shared_setup_s"]
                # Jolt checks shape validity during opening.
                reg_bytes = 0
                reg_verify = 0
            else:
                checks = ("registration_verified", "opening_verified")
                commit = (
                    record["commit_s"]
                    + record["certificate_s"]
                    + record["registration_native_s"]
                    + record["registration_wrap_s"]
                )
                opening = record["opening_native_s"] + record["opening_wrap_s"]
                setup = record["prover_setup_s"] + record["verifier_setup_s"]
                reg_bytes = record["registration_bytes"]
                reg_verify = record["registration_verifier_s"]

            require(all(record[key] is True for key in checks), f"{label} {backend}: unverified")
            for key, value in record.items():
                if key not in checks:
                    require(math.isfinite(value) and value > 0, f"{label} {backend}: invalid {key}")

            yield {
                "scenario": label,
                "backend": f"ParComm({backend})",
                "commit_phase_s": round(commit, 9),
                "opening_phase_s": round(opening, 9),
                "prover_s": round(commit + opening, 9),
                "proof_KiB": (reg_bytes + record["opening_bytes"]) / 1024,
                "verifier_s": round(reg_verify + record["opening_verifier_s"], 9),
                "peak_RSS_GiB": record["peak_rss_kib"] / 2**20,
                "setup_s": round(setup, 9),
                "verified": True,
                "registration_proof_KiB": reg_bytes / 1024 if reg_bytes else "",
                "opening_proof_KiB": record["opening_bytes"] / 1024,
                "registration_verifier_s": reg_verify or "",
                "opening_verifier_s": record["opening_verifier_s"],
                "prover_setup_s": record.get("prover_setup_s", ""),
                "verifier_setup_s": record.get("verifier_setup_s", ""),
            }


def section6_markdown(rows):
    lines = [
        "# Section 6 measurements",
        "",
        "Each row covers one commitment and one multipoint opening for Llama 3.1.",
        "Each backend ran once per case on a shared CPU server with 64 prover threads.",
        "The two backends used matching input streams. All eight runs passed verification.",
        "",
        "## First use",
        "",
        "Prover time includes commitment and opening. It excludes setup, model loading",
        "and claim generation. Totals use unrounded phase times.",
        "",
        "| Case | Backend | Commit (s) | Open (s) | Prover (s) | Proof (KiB) | Verify (s) | Peak RSS (GiB) | Setup (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['scenario']} | {row['backend']} | {row['commit_phase_s']:,.3f} "
            f"| {row['opening_phase_s']:,.3f} | {row['prover_s']:,.3f} | {row['proof_KiB']:,.3f} "
            f"| {row['verifier_s']:,.3f} | {row['peak_RSS_GiB']:,.3f} | {row['setup_s']:,.3f} |"
        )
    lines.extend(
        [
            "",
            "ParComm(Jolt) proves shape validity during opening. Its in-process verifier",
            "starts timing after decoding. ParComm(QAFold) registers the shape during",
            "commitment. Its proof sizes and verification times include registration and",
            "opening. Each single-threaded verifier includes proof reading and decoding.",
            "",
            "## ParComm(QAFold) registration and opening",
            "",
            "For an already registered shape, use the opening columns. They show the",
            "opening phase of the same run.",
            "",
            "| Case | Registration proof (KiB) | Registration verify (s) | Open (s) | Opening proof (KiB) | Opening verify (s) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        if row["backend"] == "ParComm(QAFold)":
            lines.append(
                f"| {row['scenario']} | {row['registration_proof_KiB']:,.3f} "
                f"| {row['registration_verifier_s']:,.3f} | {row['opening_phase_s']:,.3f} "
                f"| {row['opening_proof_KiB']:,.3f} | {row['opening_verifier_s']:,.3f} |"
            )
    lines.extend(
        [
            "",
            "[CSV](summary.csv) | [Records and metric definitions](reference/README.md) | "
            "[Historical results](reference/legacy-summary.md)",
        ]
    )
    return "\n".join(lines) + "\n"


def legacy_metric(text, case, name, unit):
    match = re.search(rf"\| {name} \| ([\d.]+) {unit}", text)
    require(match, f"{case}: missing {name}")
    return float(match[1])


def legacy_rows():
    for label in CASES.values():
        case = label.replace(" ", "_").replace("-", "")
        text = (REFERENCE / f"result_llama{case}.log").read_text(encoding="utf-8")
        require("verified_marker=SECTION6_E2E_VERIFIED" in text, f"{case}: missing Jolt marker")

        commit = legacy_metric(text, case, "Commit time", "s")
        opening = legacy_metric(text, case, "Open time", "s")
        setup = re.findall(r"^setup_seconds=([\d.]+)$", text, re.MULTILINE)
        yield dict(
            backend="Jolt",
            case=case,
            mode="original archived configuration",
            prover_s=commit + opening,
            commit_s=commit,
            open_s=opening,
            verifier_s=legacy_metric(text, case, "Verifier time", "s"),
            peak_rss_gib=legacy_metric(text, case, "Peak RSS", "GiB"),
            prover_setup_s=float(setup[-1]) if setup else "",
            verifier_setup_s="",
            precision="rounded original final-results table",
        )

    records = json.loads((REFERENCE / "qafold-measurements.json").read_text(encoding="utf-8-sig"))
    require(
        [entry["label"].split("-")[0] for entry in records] == list(CASES),
        "Unexpected historical QAFold cases",
    )
    for entry in records:
        case = entry["label"].split("-")[0]
        result = entry["result"]
        verification = entry["verification"]
        require(
            result["verified"] is True
            and verification["verified"] is True
            and result["cache_mode"] == "recompute"
            and result["prover_profile"]["native_openings"] == 1
            and verification["profile"]["native_openings"] == 1,
            f"{case}: expected one verified historical QAFold opening",
        )
        opening = result["opening_with_serialization_seconds"]
        total = result["total_prover_seconds"]
        require(
            abs(total - result["commit_seconds"] - opening) < 1e-8,
            f"{case}: inconsistent historical QAFold prover total",
        )
        yield dict(
            backend="QAFold",
            case=case,
            mode="low memory",
            prover_s=total,
            commit_s=result["commit_seconds"],
            open_s=opening,
            verifier_s=verification["verification_with_read_decode_seconds"],
            peak_rss_gib=entry["peak_rss_kib"] / 2**20,
            prover_setup_s=result["setup_seconds"],
            verifier_setup_s=verification["setup_seconds"],
            precision="original JSON measurements; one run",
        )


def legacy_markdown(rows):
    lines = [
        "# Historical measurements",
        "",
        "The historical QAFold runs expose shape, point and value and omit the ZK wrapper.",
        "Jolt uses the hidden relation. Its times come from rounded final tables.",
        "Both sets exclude setup. See the [Section 6 measurements](../summary.md) for the later runs.",
        "",
        "| Backend | Case | Prover s | Verifier s | Peak GiB |",
        "|---|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['backend']} | {row['case']} | {row['prover_s']:.3f} "
            f"| {row['verifier_s']:.4f} | {row['peak_rss_gib']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def csv_text(rows):
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="fail on missing or stale tables without writing"
    )
    args = parser.parse_args()
    current = list(section6_rows())
    historical = list(legacy_rows())
    outputs = {
        RESULTS / "summary.csv": csv_text(current),
        RESULTS / "summary.md": section6_markdown(current),
        REFERENCE / "legacy-summary.csv": csv_text(historical),
        REFERENCE / "legacy-summary.md": legacy_markdown(historical),
    }
    for path, content in outputs.items():
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != content:
                parser.error(f"Missing or stale {path.relative_to(RESULTS.parent)}")
        else:
            path.write_bytes(content.encode("utf-8"))
    if args.check:
        print("Section 6 and historical summaries match their reference records.")
    else:
        print(outputs[RESULTS / "summary.md"], end="")


if __name__ == "__main__":
    main()
