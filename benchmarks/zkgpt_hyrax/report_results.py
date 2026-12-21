#!/usr/bin/env python3
"""Validate and summarize an archived four-case zkGPT experiment bundle."""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "experiment", type=Path, help="local archive with source and result manifests"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without Python optimization so archive checks are enabled")
    experiment = args.experiment
    archive = experiment / "results-once.tar.gz"
    if not archive.is_file():
        parser.error(
            "Expected an archived experiment with results-once.tar.gz, not run_models.py output"
        )
    expected = (experiment / "results-once.sha256").read_text().split()[0]
    assert sha(archive) == expected, "archive digest mismatch"
    evidence = experiment / "evidence"
    if not evidence.exists():
        evidence.mkdir()
        with tarfile.open(archive) as tf:
            assert sum(m.size for m in tf.getmembers()) < 2**31
            for m in tf.getmembers():
                assert m.isfile() or m.isdir()
                assert (evidence / m.name).resolve().is_relative_to(evidence.resolve())
            tf.extractall(evidence, filter="data")
    manifest = json.loads((evidence / "artifacts-sha256.json").read_text())
    for name, digest in manifest.items():
        assert sha(evidence / name) == digest, name
    assert (evidence / "exit.status").read_text().strip() == "0"
    assert "ALL_REQUESTED_CASES_VERIFIED" in (evidence / "run.log").read_text()
    assert "ADAPTER_TESTS_PASSED" in (evidence / "tests.log").read_text()
    records = json.loads((evidence / "results/summary.json").read_text())
    cases = json.loads((experiment / "cases.json").read_text())
    assert len(records) == 4 and {r["scenario"] for r in records} == set(cases)
    package = json.loads((experiment / "source-package.json").read_text())
    assert sha(experiment / "source.tar.gz") == package["sha256"]
    assert json.loads((evidence / "source-sha256.json").read_text()) == json.loads(
        (experiment / "source-sha256.json").read_text()
    )
    lines = [
        "zkGPT Hyrax extraction: four single-run CPU PCS benchmarks",
        "Upstream zkGPT commit: 8fcde848e96da815ce3324fa5e25f605d290402c",
        "mcl commit: 0ede57b846f02298bd80995533fb789f9067d86e; curve mcl::BN254",
        "Scope: homomorphic size-grouped standalone PCS, public evaluation, no ZK wrapper.",
        "Native signed-integer commitment kernel and recursive IPA equations; adapter supplies",
        "48-thread execution, hash-to-curve setup, SHA-256 Fiat-Shamir and independent verification.",
        "8-bit: W8A8 signed integers. 16-bit: BF16 raw bits interpreted as signed int16.",
        "Runs per scenario: 1. Prover threads: 48. Independent verifier threads: 1.",
        "Prover = commit + aggregation + native opening/serialization. Input/setup excluded.",
        "Verifier includes read/decode and commitment aggregation. Verifier setup excluded.",
        "Proof bytes exclude original row commitments and public layout; commitment bytes are separate.",
        "Peak RSS: complete prover process, including setup and input loading.",
        "Unrelated concurrent workloads were preserved; inspect load.jsonl for timing context.",
        "This is not complete zkGPT inference, not ParComm, and not the previous poly-commit Hyrax run.",
        "source_archive_sha256 = " + package["sha256"],
        "results_archive_sha256 = " + expected,
        "evidence = evidence/",
        "",
        "| Scenario | Commit (s) | Open incl. batch (s) | Prover (s) | Proof (KiB) | Independent verifier (s) | Peak RSS (GiB) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    table, setup = [], []
    for name in cases:
        r = next(x for x in records if x["scenario"] == name)
        directory = evidence / "results" / name
        v = json.loads((directory / "independent-verify.json").read_text())
        inp = json.loads((directory / "input.json").read_text())
        assert r["runs"] == 1 and r["threads"] == 48 and r["group_count"] == 5
        assert r["matrix_count"] == (291 if name.startswith("8B") else 723)
        assert r["verified_in_process"] and v["verified"] and not r["zero_knowledge"]
        assert inp["sha256"] == inp["expected_sha256"] == cases[name][-1] == r["input_sha256"]
        assert inp["bytes"] == cases[name][-2] * (1 if name.endswith("8bit") else 2)
        for filename, digest in r["artifact_sha256"].items():
            assert sha(directory / "pcs" / filename) == digest
        assert (
            sum(p.stat().st_size for p in (directory / "pcs").glob("group-*.proof"))
            == r["proof_bytes"]
        )
        assert (directory / "pcs/commitments.bin").stat().st_size == r["commitment_bytes"]
        assert abs(r["prover_seconds"] - r["commit_seconds"] - r["open_seconds"]) < 1e-7
        for log in ["resources.log", "verify-resources.log"]:
            assert "Exit status: 0" in (directory / log).read_text()
        resources = (directory / "resources.log").read_text()
        rss = int(
            next(
                line.split(":")[1].strip()
                for line in resources.splitlines()
                if "Maximum resident set size" in line
            )
        )
        # /usr/bin/time includes process teardown, which can equal or exceed the
        # in-program getrusage sample. Report the complete process high-water mark.
        assert rss >= r["peak_rss_kib"]
        row = dict(
            scenario=name,
            commit_seconds=r["commit_seconds"],
            open_seconds=r["open_seconds"],
            prover_seconds=r["prover_seconds"],
            proof_kib=r["proof_bytes"] / 1024,
            independent_verifier_seconds=v["verify_decode_io_seconds"],
            peak_rss_gib=rss / 2**20,
            commitment_kib=r["commitment_bytes"] / 1024,
            prover_setup_seconds=r["setup_seconds"],
            verifier_setup_seconds=v["setup_seconds"],
        )
        table.append(row)
        lines.append(
            f"| {name} | {row['commit_seconds']:.3f} | {row['open_seconds']:.3f} | {row['prover_seconds']:.3f} | {row['proof_kib']:.3f} | {row['independent_verifier_seconds']:.6f} | {row['peak_rss_gib']:.3f} |"
        )
        setup.append(
            f"{name}: prover_setup={row['prover_setup_seconds']:.6f}s; verifier_setup={row['verifier_setup_seconds']:.6f}s; commitment={row['commitment_kib']:.3f}KiB"
        )
    lines += [
        "",
        "=== Separate setup and commitment sizes ===",
        *setup,
        "",
        "=== Complete measurement records ===",
        json.dumps(records, indent=2),
        "",
    ]
    target = experiment / "result_zkgpt_hyrax_4scenarios.log"
    text = "\n".join(lines)
    if target.exists() and target.read_text() != text:
        backup = experiment / "previous_result_zkgpt_hyrax_4scenarios.log"
        if not backup.exists():
            backup.write_text(target.read_text())
    target.write_text(text)
    (experiment / "report.json").write_text(json.dumps(table, indent=2) + "\n")
    print(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
