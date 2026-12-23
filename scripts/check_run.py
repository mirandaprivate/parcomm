#!/usr/bin/env python3
"""Check one private Cargo run and print its first-use table without publishing logs."""

import argparse
import json
import math
import sys
from pathlib import Path

if __package__:
    from .summarize import CASES, require
else:
    from summarize import CASES, require

BACKENDS = {"dory": "ParComm(Dory)", "qafold": "ParComm(QAFold ZK)"}
METRICS = ("commit_s", "open_s", "prover_s", "proof_KiB", "verifier_s", "peak_RSS_GiB", "setup_s")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_qafold(folder, metrics):
    native = read(folder / "native.log")
    verified = read(folder / "native-verify.log")
    field = "koalabear-ext4" if metrics["case"].endswith("16") else "f65521-ext8"
    require(
        verified["verified"] is True
        and verified["threads"] == 1
        and native["threads"] == metrics["prover_threads"],
        "Native check failed",
    )
    joint = read(folder / "verify-registered.log")
    require(
        joint["verified"] is True
        and joint["registration_verified"] is True
        and joint["zk"] is True
        and joint["backend"] == metrics["opening_backend"]
        and joint["field"] == field
        and joint["registration_verifications"] == 1
        and joint["count"] == len(joint["openings"]) == 1
        and joint["openings"][0]["verified"] is True,
        "Joint check failed",
    )
    size = verifier = 0
    setup = native["setup_seconds"]
    commit = native["commit_seconds"] + native["certificate_issue_seconds"]
    commit += native["registration_prove_seconds"]
    opening = native["opening_with_serialization_seconds"]
    for phase, prover, check, kind in [
        ("registration", "register", "verify-registration", "registration"),
        ("opening", "prove", "verify", "joint"),
    ]:
        backend = f"parcomm-section6-{kind}-wiring-v6"
        require(metrics[phase + "_backend"] == backend, f"Unexpected {phase} backend")
        proof = folder / "public" / (phase + ".bin")
        length = proof.stat().st_size
        with proof.open("rb") as stream:
            magic = b"PCS6WR06" if phase == "registration" else b"PCS6WJ06"
            require(stream.read(8) == magic, f"Unexpected {phase} proof format")
        p, v = read(folder / (prover + ".log")), read(folder / (check + ".log"))
        for record in (p, v):
            require(
                record["verified"] is True
                and record["zk"] is True
                and record["backend"] == backend
                and record["field"] == field
                and record["proof_bytes"] == length > 0,
                f"Invalid {phase} record",
            )
            setup += record["circuit_setup_seconds"] + record["zk_setup_seconds"]
        if phase == "registration":
            commit += p["wrapper_prover_seconds"]
        else:
            require(joint["openings"][0]["proof_bytes"] == length, "Joint proof length mismatch")
            opening += p["wrapper_prover_seconds"]
        size += length
        verifier += v["independent_verifier_seconds"]
    peak = max(int((folder / f"{s}.rss-kib").read_text()) for s in ("native", "register", "prove"))
    return commit, opening, commit + opening, size / 1024, verifier, peak / 2**20, setup


def check_dory(folder, metrics):
    lines = (folder / "run.log").read_text(encoding="utf-8").splitlines()
    fields = dict(line.split("=", 1) for line in lines if "=" in line)
    require(
        fields["verified_marker"] == "SECTION6_E2E_VERIFIED"
        and fields["shape_validity_proof_status"] == "verified"
        and fields["decoded_proof_verified"] == "true"
        and int(fields["rayon_threads"]) == metrics["prover_threads"],
        "Dory check failed",
    )
    return (
        float(fields["commit_phase_seconds"]),
        float(fields["opening_prove_seconds"]),
        float(fields["total_prover_seconds"]),
        int(fields["opening_proof_size_bytes"]) / 1024,
        float(fields["opening_verify_seconds"]),
        int(fields["peak_rss_kib"]) / 2**20,
        float(fields["setup_seconds"]),
    )


def check_run(root, complete=False):
    folders = {d.name for d in root.iterdir() if d.is_dir()}
    expected = {f"{backend}-{case}" for case in CASES for backend in BACKENDS}
    require(folders, "Empty run")
    if complete:
        require(folders == expected, "Expected all four model pairs (eight rows)")
    rows = []
    for case in (*CASES, "smoke", "smoke16"):
        for backend, label in BACKENDS.items():
            folder = root / f"{backend}-{case}"
            if folder.name not in folders:
                continue
            folders.remove(folder.name)
            m = read(folder / "metrics.json")
            threads = 64 if case in CASES else (2 if backend == "dory" else 4)
            require(
                (folder / "status.txt").read_text().strip() == "success"
                and m["verified"] is True
                and m["prover_threads"] == threads
                and m["case"] == case
                and m["backend"] == label,
                f"{folder.name}: unexpected run profile",
            )
            values = check_qafold(folder, m) if backend == "qafold" else check_dory(folder, m)
            for key, value in zip(METRICS, values, strict=True):
                require(
                    math.isfinite(value)
                    and value > 0
                    and math.isclose(value, m[key], rel_tol=0, abs_tol=1e-9),
                    f"{folder.name}: inconsistent {key}",
                )
            # Dory logs each phase independently to six decimal places.
            require(
                abs(values[0] + values[1] - values[2]) <= (1.5e-6 if backend == "dory" else 1e-9),
                f"{folder.name}: invalid prover sum",
            )
            rows.append([case, label, *values])
    require(
        not folders, "Select one Cargo run directory containing only Dory and/or wrapped QAFold."
    )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Private runs/bench-* directory printed by Cargo")
    parser.add_argument("--all", action="store_true", help="Require all four model pairs")
    args = parser.parse_args()
    try:
        rows = check_run(args.run, args.all)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        sys.exit(f"Run check failed: {error}")
    print("| Case | Backend | " + " | ".join(METRICS) + " |")
    print("|---|---|" + "---:|" * len(METRICS))
    for case, label, *values in rows:
        print(f"| {case} | {label} | " + " | ".join(f"{x:.6f}" for x in values) + " |")


if __name__ == "__main__":
    main()
