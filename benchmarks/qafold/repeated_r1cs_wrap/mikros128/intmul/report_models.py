"""Audit the four 64-thread server runs against the frozen v10 baseline."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import tarfile
from compare_models import load, compare

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("v10_audit", HERE.parent / "shift/server/report.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
BASE = audit.SOURCE
PATCH = "8157ec1c4885200b14d43d3c9298af822a59f2512bc353b687d723699001ce38"
OVERLAY = "0b3fcc81f480141fa907d8030ab44a80b63f38be6342ca2fa065fa99217ccb0d"
MANIFEST = "1200b6479f9976a695b9f56aecdbe97f96d6bf11f2511e73a950ef642ae99733"
SOURCE_LIST = "8e104ce75576a2745dab688fe7a6b81d12c9cbe6a895bf471f7a022dfa0f7bac"
DELTA = {"binius/crates/prover/src/protocols/intmul/prove.rs",
         "binius/crates/prover/src/protocols/intmul/witness.rs",
         "binius/crates/ip-prover/src/prodcheck/mod.rs",
         "binius/crates/ip-prover/src/sumcheck/mle_store.rs"}


def check_sources(before, after):
    audit.check(audit.sha(before / "shift-four.tar.gz") == BASE, "baseline overlay")
    audit.check(audit.sha(after / "intmul.patch") == PATCH, "uploaded patch")
    audit.check(audit.sha(after / "manifest.sha256") == MANIFEST, "new manifest")
    audit.check(audit.sha(after / "shift-four.tar.gz") == OVERLAY, "rebuilt local overlay")
    with tarfile.open(after / "shift-four.tar.gz", "r:gz") as archive:
        expected = audit.hashes(after / "manifest.sha256")
        actual = {item.name.removeprefix("./"): hashlib.sha256(archive.extractfile(item).read()).hexdigest()
                  for item in archive if item.isfile()}
        audit.check(actual.pop("manifest.sha256") == MANIFEST and actual == expected, "overlay files")
        audit.check(expected["source.sha256"] == SOURCE_LIST, "source list")
        sources = dict(line.split("  ", 1)[::-1]
                       for line in archive.extractfile("./source.sha256").read().decode().splitlines())
    old = audit.hashes(before / "evidence/source.sha256")
    audit.check(old.keys() == sources.keys() and {k for k in old if sources[k] != old[k]} == DELTA,
                "changes outside IntMul kernels")
    audit.check(all(sources[k] == expected["overlay/" + k] for k in DELTA), "kernel hashes")
    print(f"Matched {len(sources)} source entries with four expected changes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--sources-only", action="store_true")
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--report-shift-drift", action="store_true")
    args = parser.parse_args()
    before, after = args.before.resolve(strict=True), args.after.resolve(strict=True)
    check_sources(before, after)
    old = load(before)
    audit.check(audit.validate_run(before, before / "evidence", False) == list(audit.CASES),
                "baseline evidence")
    for key in old:
        row = audit.audit(before / "evidence", key)
        audit.check(all(row[k] == old[key][k] for k in ("proof_sha256", "input_sha256", "wrap_s",
            "native_s", "total_prover_s", "native_iop_intmul_s")), "baseline table")
    if args.sources_only:
        return
    # The original audit pins its own overlay. Bind this local module instance
    # to the independently reconstructed one before checking the new export.
    audit.SOURCE = OVERLAY
    if not (after / "evidence").exists():
        audit.report(after, args.partial)
    done = audit.validate_run(after, after / "evidence", args.partial)
    for filename in ("native.sha256", "converters.sha256", "options.txt", "plans.json",
                     "expected-inputs.json", "public.sha256"):
        audit.check(audit.sha(before / "evidence" / filename) ==
                    audit.sha(after / "evidence" / filename), filename)
    new = load(after, args.partial)
    audit.check(set(done) == set(new), "completion flags")
    for key in done:
        row = audit.audit(after / "evidence", key)
        audit.check(all(row[k] == new[key][k] for k in ("proof_sha256", "input_sha256", "wrap_s",
            "native_s", "total_prover_s", "native_iop_intmul_s")), "new table")
        counters = [json.loads((directory / "evidence" / key / "phase_totals.json").read_bytes())
                    for directory in (before, after)]
        for metric in ("single_private_words", "single_template_rows", "single_instances",
                       "single_and", "single_zero", "single_imul", "single_bmul", "outer_mul"):
            audit.check(counters[0][metric] == counters[1][metric], key + " " + metric)
        wrappers = [json.loads((directory / "evidence" / key / "wrapper.json").read_bytes())
                    for directory in (before, after)]
        workload = [{k: v for k, v in w.items() if not k.endswith("_seconds")} for w in wrappers]
        audit.check(workload[0] == workload[1], key + " workload or protocol")
    pairs = compare(old, new, report_shift_drift=args.report_shift_drift)
    for row in pairs:
        if row["shift_refs_delta"]:
            print(row["case"], "shifted operand references", row["before_shift_refs"],
                  "->", row["after_shift_refs"])
    print("Verified model pairs", len(pairs))


if __name__ == "__main__":
    main()
