#!/usr/bin/env python3
"""Audit the four joint v16 receipts against v10 and the two earlier v16 runs.

Run locally with the wrapper's Python environment. This checks the archived
independent verifier receipts and proof bindings without executing archive code.
"""
import argparse
import csv
import importlib.util
import json
import math
from pathlib import Path
import re
import tempfile

HERE = Path(__file__).resolve().parent
CAP = HERE.parents[1] / "build/stream-cap-8b-20261216"
CAP_RESULTS = "e5f28ce97813e55ded6b6ff6422efd36f29fc1e882592717b307ce31073b7b07"
CAP_SOURCE = "ac55d944e33956c73fea1108da45d0f454cfff8884e4bf93c23ab448c0b7296f"
JOINT_SOURCE = "3470b61092e2da759fb41d1fdb95f4dfc855d7200fa6f1a8afd0dd8dc791d2d4"


def load_audit():
    spec = importlib.util.spec_from_file_location("v16_audit", HERE.parent / "stream_cap/report_server.py")
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    return audit


# validate_run reads its module's CASES. Keep the two original cases intact.
cap, joint = load_audit(), load_audit()
v10 = cap.v10
joint.CASES = v10.CASES
check, read, sha, hashes = v10.check, v10.read, v10.sha, v10.hashes


def validate_joint(run, ev, base, previous, previous_binary):
    check(joint.source_digest(run, ev) == JOINT_SOURCE, "wrong joint source package")
    manifest = hashes(ev / "manifest.sha256")
    for name in ("patch-base.sha256", "patched.sha256"):
        check(sha(ev / name) == manifest[name], "unbound " + name)
    check(hashes(ev / "patch-base.sha256") == {
        "parcomm-v16-stream-cap-8b-20261216-source.tar.gz": CAP_SOURCE
    }, "wrong patch base")
    patched = hashes(ev / "patched.sha256")
    prior = hashes(previous / "manifest.sha256")
    prior.pop("run_once.sh")
    tests = "tree/benchmarks/qafold/repeated_r1cs_wrap/tests/"
    check(set(patched) == set(prior) | {tests + "check_joint_pcs.rs", tests + "support/reference_index.rs"},
          "incomplete patched source tree")
    runners = {name: patched[name] for name in hashes(previous / "runner.sha256") if name != "run_once.sh"}
    runners["run_once.sh"] = manifest["run_once.sh"]
    check(hashes(ev / "runner.sha256") == runners, "runner hashes")
    binary = joint.validate_run(run, ev, base)
    check(binary != previous_binary, "unchanged v16 wrapper binary")
    log = (ev / "tests.log").read_text(encoding="utf8")
    for test in ("all_rounds_match_the_old_prover", "fused_transparent_matches_scalar_claims",
                 "stream_mask_preserves_all_encoded_symbols"):
        check(log.splitlines().count(f"test {test} ... ok") == 1, "missing test " + test)
    check(sorted(re.findall(r"(?m)^test result: ok\. (\d+) passed; 0 failed;", log)) == ["1", "2", "82"],
          "incomplete test suites")
    return binary


def check_published(directory, rows):
    with (directory / "wrap_timings.csv").open(encoding="utf8", newline="") as f:
        published = list(csv.DictReader(f))
    check(published == [{k: str(v) for k, v in row.items()} for row in rows.values()],
          f"archived receipts differ from {directory}/wrap_timings.csv")


def profile(ev, row):
    key = row["case"]
    phase = read(ev / key / "phase_totals.json")
    entry = read(ev / "expected-inputs.json")[key + "-recompute"]
    capacity = read(ev / key / "capacity.json")
    check(0 < entry["active_entries"] <= capacity["max_entries"] <= entry["logical_entries"],
          key + " capacity or padding")
    row.update(active_entries=entry["active_entries"], logical_entries=entry["logical_entries"],
               max_entries=capacity["max_entries"], packed_log=entry["packed_log"])
    for name in ("single_imul", "native_shift_g_s", "native_shift_monster_s", "merkle_build_s", "merkle_rebuild_s"):
        values = phase[name]
        check(len(values) == 1 and type(values[0]) in (int, float) and math.isfinite(values[0]) and values[0] >= 0,
              f"{key} {name}")
        row[name] = values[0]
    row["shift_and_spartan_pcs_s"] = row["native_shift_total_s"] + row["spartan_and_joint_pcs_s"]
    return row


def compare(old, new):
    diff = cap.compare(old, new)
    for name in ("zk_commit_s", "zk_bind_s", "native_iop_binmul_s", "verifier_RSS_GiB", "single_imul",
                 "native_shift_g_s", "native_shift_monster_s", "shift_and_spartan_pcs_s"):
        diff["before_" + name] = old[name]
        diff["after_" + name] = new[name]
        diff["saved_" + name] = old[name] - new[name]
    for name in ("native_shift_total_s", "spartan_and_joint_pcs_s", "shift_and_spartan_pcs_s"):
        diff[name[:-2] + "_reduction_pct"] = 100 * (1 - new[name] / old[name])
    return diff


def publish(run, ev, summary):
    outputs = {
        "wrap_timings.csv": cap.csv_bytes(summary["rows"]),
        "before_vs_after.csv": cap.csv_bytes(summary["vs_v10"]),
        "stream_cap_vs_joint.csv": cap.csv_bytes(summary["vs_stream_cap"]),
        "result_v16_joint_4scenarios.json": (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode(),
    }
    for name, data in outputs.items():
        path = run / name
        check(not path.is_symlink() and (not path.exists() or path.read_bytes() == data),
              f"refusing to replace {path}")
    dest = run / "evidence"
    check(not dest.is_symlink(), "unsafe evidence directory")
    if dest.exists():
        def inventory(root):
            return {p.relative_to(root): sha(p) for p in root.rglob("*") if p.is_file()}
        check(inventory(ev) == inventory(dest), "existing evidence differs")
    else:
        ev.rename(dest)
    for name, data in outputs.items():
        if not (run / name).exists():
            with (run / name).open("xb") as out:
                out.write(data)


def report(run):
    with tempfile.TemporaryDirectory(dir=run) as tmp:
        root = Path(tmp)
        check(v10.unpack(cap.BASE, root / "v10") == cap.BASE_SHA, "wrong v10 archive")
        base = root / "v10/evidence"
        old = {key: v10.audit(base, key) for key in v10.CASES}
        for key, row in old.items():
            row["native_tree_cached_bytes"] = read(base / key / "result.json")["native"]["native_tree_cached_bytes"]
        check_published(cap.BASE, old)

        check(v10.unpack(CAP, root / "cap") == CAP_RESULTS, "wrong stream_cap archive")
        previous = root / "cap/evidence"
        check(cap.source_digest(CAP, previous) == CAP_SOURCE, "wrong stream_cap source")
        previous_binary = cap.validate_run(CAP, previous, base)
        earlier = {key: cap.audit(previous, base, key, old[key]) for key in cap.CASES}
        check_published(cap.HERE / "server-20261216", earlier)

        digest = v10.unpack(run, root)
        ev = root / "evidence"
        binary = validate_joint(run, ev, base, previous, previous_binary)
        latest = {key: profile(ev, joint.audit(ev, base, key, old[key])) for key in joint.CASES}
        summary = dict(
            backend=joint.BACKEND, variant="joint", trials=1, all_verified=True,
            prover_threads=64, verifier_threads=1, merged_switches=2,
            scope="Private Llama 3.1 parameter openings. Each comparison uses one measurement per build.",
            timing="Prover = native + wrap. Wrap = witness + ZK prove. Setup, input, claim generation and "
                   "self-check are separate. Independent verification includes proof input. Peak RSS is the "
                   "larger of the native and wrapper process peaks. Merkle timers overlap other stages.",
            baseline="active_prefix/server-20261216", baseline_sha256=cap.BASE_SHA,
            stream_cap="stream_cap/server-20261216", stream_cap_results_sha256=CAP_RESULTS,
            stream_cap_source_sha256=CAP_SOURCE, stream_cap_binary_sha256=previous_binary,
            source_sha256=JOINT_SOURCE, patched_manifest_sha256=sha(ev / "patched.sha256"),
            binary_sha256=binary, results_sha256=digest, rows=list(latest.values()),
            vs_v10=[compare(profile(base, old[key]), latest[key]) for key in v10.CASES],
            vs_stream_cap=[compare(profile(previous, earlier[key]), latest[key]) for key in cap.CASES])
        publish(run, ev, summary)
    for row in latest.values():
        print(f"{row['case']} verified, wrap {row['wrap_s']:.6f} s, total prover {row['total_prover_s']:.6f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    report(parser.parse_args().run_directory.resolve(strict=True))
