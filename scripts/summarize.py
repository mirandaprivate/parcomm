#!/usr/bin/env python3
"""Rebuild the Section 6 tables from the Dory and QAFold v6 measurements."""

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


def check_dory(detail, expected):
    label = detail["case"]
    totals = {
        "commit_s": expected["commit_s"],
        "opening_s": expected["opening_s"],
        "opening_proof_bytes": expected["opening_bytes"],
        "verifier_ms": 1000 * expected["opening_verifier_s"],
    }
    for key, total in totals.items():
        parts = detail[key].values()
        require(
            all(value >= 0 for value in parts)
            and math.isclose(math.fsum(parts), total, rel_tol=0, abs_tol=1e-9),
            f"{label}: Dory {key} breakdown mismatch",
        )
    peaks = list(detail["cumulative_peak_rss_kib"].values())
    require(peaks == sorted(peaks) and peaks[0] > 0, f"{label}: invalid cumulative RSS")
    require(peaks[-1] == expected["peak_rss_kib"], f"{label}: RSS mismatch")
    require(detail["kappa"] == (32 if label.endswith("16") else 64), f"{label}: unexpected kappa")
    require(detail["commitment_bytes"] > 0, f"{label}: missing persistent commitment")


def check_qafold(detail, pair, metadata):
    label = pair["case"]
    expected = pair["qafold"]
    field = "koalabear-ext4" if label.endswith("16") else "f65521-ext8"
    require(detail["field"] == pair["qafold_field"] == field, f"{label}: unexpected QAFold field")

    def check_time(key, seconds):
        require(
            math.isclose(seconds, expected[key], rel_tol=0, abs_tol=1e-9),
            f"{label}: QAFold {key} breakdown mismatch",
        )

    phases = ("registration", "opening")
    for name in phases:
        stage = detail[name]
        require(
            stage["backend"] == metadata[name + "_backend"], f"{label}: {name} backend mismatch"
        )
        digest = pair["qafold_proof_sha256"][name]
        require(re.fullmatch("[0-9a-f]{64}", digest), f"{label}: invalid {name} proof digest")
        check_time(name + "_wrap_s", stage["witness_s"] + stage["zk_prover_s"])
        check_time(name + "_verifier_s", stage["read_decode_s"] + stage["zk_verifier_s"])
        sizes = stage["proof_bytes"]
        require(
            sizes["header"] == 48
            and sizes["wiring_trailer"] == 16
            and all(size > 0 for size in sizes.values())
            and sum(sizes.values()) == expected[name + "_bytes"]
            and sizes["shift"] + sizes["matrix"] + sizes["wiring_trailer"]
            == expected[name + "_wiring_bytes"],
            f"{label}: QAFold {name} proof breakdown mismatch",
        )

    check_time(
        "prover_setup_s",
        detail["native_setup_s"] + sum(detail[name]["prover_setup_s"] for name in phases),
    )
    check_time("verifier_setup_s", sum(detail[name]["verifier_setup_s"] for name in phases))
    peak = max(detail["peak_rss_kib"][cmd] for cmd in ("native", "register", "prove"))
    require(peak == expected["peak_rss_kib"], f"{label}: QAFold peak RSS mismatch")


def section6_records():
    folder = REFERENCE / "section6"
    names = ("measurements.json", "dory-breakdown.json", "qafold-breakdown.json")
    files = {name: (folder / name).read_bytes() for name in names}
    checksums = (folder / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    require(
        checksums
        == [f"{hashlib.sha256(data).hexdigest()}  {name}" for name, data in files.items()],
        "Section 6 measurement checksum mismatch",
    )
    data, dory, qafold = (json.loads(content) for content in files.values())
    require(
        data["schema"] == 2
        and data["registration_backend"] == "parcomm-section6-registration-wiring-v6"
        and data["opening_backend"] == "parcomm-section6-joint-wiring-v6"
        and data["prover_threads"] == 64
        and data["qafold_verifier_threads"] == 1,
        "Unexpected Section 6 wrapper or thread count",
    )
    for record in (data, dory, qafold):
        require(
            [case["case"] for case in record["cases"]] == list(CASES), "Unexpected Section 6 cases"
        )
    for backend, detail, source in (
        ("jolt", dory, "dory/results.tar.gz"),
        ("qafold", qafold, "qafold/summary.json"),
    ):
        require(
            detail["date"] == data[backend + "_date"]
            and detail["source_sha256"][source] == data["source_sha256"][source],
            f"{backend}: inconsistent measurement source",
        )

    for index, pair in enumerate(data["cases"]):
        check_dory(dory["cases"][index], pair["jolt"])
        info = qafold["cases"][index]
        check_qafold(info, pair, data)
        capacity = dory["cases"][index]
        require(
            0 < info["tensor_count"] <= capacity["max_matrices"]
            and 0 < info["bucket_count"] <= capacity["max_buckets"]
            and info["logical_log"] == capacity["capacity_log"]
            and info["naive_entries"] >= info["stream_entries"]
            and 0 < info["physical_entries"] <= info["stream_entries"] <= 2 ** info["logical_log"],
            f"{pair['case']}: inconsistent model geometry or public capacity",
        )
    return data


def section6_rows(data):
    for pair in data["cases"]:
        label = CASES[pair["case"]]
        for backend in ("Jolt", "QAFold"):
            record = pair[backend.lower()]
            date = data[backend.lower() + "_date"]
            wrapper = ""
            wiring = ""
            if backend == "Jolt":
                checks = ("shape_verified", "decoded_proof_verified")
                commit = record["commit_s"]
                opening = record["opening_s"]
                setup = record["shared_setup_s"]
                # Jolt checks shape validity during opening.
                reg_bytes = 0
                reg_verify = 0
            else:
                checks = (
                    "registration_verified",
                    "opening_verified",
                    "native_verified",
                    "application_verified",
                )
                wrapper = "v6"
                wiring = (
                    record["registration_wiring_bytes"] + record["opening_wiring_bytes"]
                ) / 1024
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
                "measurement_date": date,
                "qafold_wrapper": wrapper,
                "wiring_proof_KiB": wiring,
            }


def section6_markdown(rows):
    lines = [
        "# Section 6 measurements with the QAFold v6 wrapper",
        "",
        "Each row covers one commitment and one multipoint opening for Llama 3.1.",
        "Each backend ran once per case on a shared CPU server with 64 prover threads.",
        f"ParComm(Jolt) uses the Dory measurements from {rows[0]['measurement_date']}.",
        f"ParComm(QAFold) uses the v6 runs from {rows[1]['measurement_date']}.",
        "All eight runs passed verification. The runs took place under different loads.",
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
            f"| {row['verifier_s']:,.6f} | {row['peak_RSS_GiB']:,.3f} | {row['setup_s']:,.3f} |"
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
                f"| {row['registration_verifier_s']:,.6f} | {row['opening_phase_s']:,.3f} "
                f"| {row['opening_proof_KiB']:,.3f} | {row['opening_verifier_s']:,.6f} |"
            )
    lines.extend(
        [
            "",
            "The v6 wrapper proves the preprocessed shift and Spartan matrix evaluations.",
            "The CSV reports their combined size in `wiring_proof_KiB`.",
            "These bytes are already included in the proof totals.",
            "",
            "[CSV](summary.csv) | [Records and definitions](reference/README.md) | "
            "[Dory breakdown](reference/section6/dory-breakdown.json) | "
            "[QAFold breakdown](reference/section6/qafold-breakdown.json)",
        ]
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
    rows = list(section6_rows(section6_records()))
    outputs = {
        RESULTS / "summary.csv": csv_text(rows),
        RESULTS / "summary.md": section6_markdown(rows),
    }
    for path, content in outputs.items():
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != content:
                parser.error(f"Missing or stale {path.relative_to(RESULTS.parent)}")
        else:
            path.write_bytes(content.encode("utf-8"))
    if args.check:
        print("Section 6 summaries match the Dory and QAFold v6 records.")
    else:
        print(outputs[RESULTS / "summary.md"], end="")


if __name__ == "__main__":
    main()
