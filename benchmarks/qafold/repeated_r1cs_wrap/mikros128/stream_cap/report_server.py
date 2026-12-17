#!/usr/bin/env python3
"""Audit the two 8B receipts from swiftlab and compare against active-prefix v10.

Run with the same Python blake3 dependency as run_outer.py. No archive member
is executed. A receipt audit checks the independent verifier's recorded outcome.
"""
import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import re
import tarfile
import tempfile

from blake3 import blake3

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2] / "active_prefix/server-20261216"
BASE_SHA = "aa29bfd4e692ef91be085a014b1c0bb60b552fb07f73f2da2a57213b29186b95"
CASES = ("8b8", "8b16")
BACKEND = "parcomm-single-packed-v16"
spec = importlib.util.spec_from_file_location("v10_audit", HERE.parent / "shift/server/report.py")
v10 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v10)
check, read, sha, hashes = v10.check, v10.read, v10.sha, v10.hashes


def source_digest(run, ev):
    package = run / "source.tar.gz"
    digest_file = run / "source.sha256"
    fingerprint = sha(package)
    check(hashes(digest_file) == {"source.tar.gz": fingerprint}, "source digest")
    manifest = hashes(ev / "manifest.sha256")
    expected = {**manifest, "manifest.sha256": sha(ev / "manifest.sha256")}
    seen = set()
    with tarfile.open(package, "r:gz") as tf:
        for item in tf:
            if item.isdir():
                continue
            name = item.name.removeprefix("./")
            check(item.isfile() and name in expected and name not in seen, f"unexpected source {name!r}")
            digest = hashlib.sha256()
            with tf.extractfile(item) as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    digest.update(block)
            check(digest.hexdigest() == expected[name], "source hash " + name)
            seen.add(name)
    check(seen == expected.keys(), "missing source files")
    return fingerprint


def validate_run(run, ev, base):
    check((run / "exit.status").read_text().strip() == "0", "failed run")
    log = (run / "run.log").read_text(encoding="utf8").strip()
    check(log.endswith("ALL_REQUESTED_CASES_VERIFIED") and log.count("ALL_REQUESTED_CASES_VERIFIED") == 1,
          "missing completion marker")
    check(log == (ev / "runner.log").read_text(encoding="utf8").strip() + "\nALL_REQUESTED_CASES_VERIFIED",
          "runner log mismatch")
    timeline = (ev / "timeline").read_text()
    check({p.parent.name for p in ev.glob("*/result.json")} == set(CASES), "wrong case set")
    for key in CASES:
        check(timeline.count(f" start {key}\n") == timeline.count(f" finish {key} code=")
              == timeline.count(f" finish {key} code=0\n") == 1, key + " run count")
    for name in ("expected-inputs.json", "plans.json", "converters.sha256"):
        check(sha(ev / name) == sha(base / name), "changed " + name)
    check(sha(ev / "previous-binaries.sha256") == sha(base / "binaries.sha256"), "baseline binaries")
    check(hashes(ev / "vendor.digest") == {
        "-": "cadb559c9dbda934fc7e664c41eb16663c12de7a299a2cf00219e7f1061bdbf4"
    }, "vendor digest")
    old, new = [hashes(root / "binaries.sha256") for root in (base, ev)]
    native = {k: v for k, v in old.items() if k.startswith("native/")}
    exe = "tree/target/release/model_zk"
    check(len(native) == 2 and native.items() <= new.items() and set(new) == set(native) | {exe}
          and old[exe] != new[exe], "expected unchanged native and rebuilt wrapper")
    options = (ev / "options.txt").read_text().splitlines()
    check({"PARCOMM_CUT_LOG=14", "PARCOMM_STREAM_MASK=1", "PARCOMM_STREAM_CAP=1",
           "PARCOMM_OUTER_TREE_CACHE_BYTES=268435456", "PARCOMM_OUTER_MEMORY_BYTES=365072220160",
           "PARCOMM_OUTER_TREE_PROFILE=1", "PARCOMM_OUTER_CHIP_PROFILE=1"} == set(options)
          and len(options) == 7, "cache or streaming options")
    tests = (ev / "tests.log").read_text(encoding="utf8")
    check(re.search(r"test result: ok\. [1-9]\d* passed; 0 failed;", tests)
          and "test result: FAILED" not in tests, "library tests")
    for test in ("stream_cap_matches_full_tree_transcript", "reject_mixed_outer_hashes_below_frame",
                 "direct_hash_packed_guard_checks_all_columns"):
        check(re.search(rf"(?m)^test .*{test} \.\.\. ok$", tests), "missing test " + test)
    smoke = (ev / "smoke.log").read_text(encoding="utf8")
    for field in ("f65521-ext8", "koalabear-ext4"):
        check(smoke.count("Verified v16 CLI " + field) == 1, "smoke " + field)
    return new[exe]


def frame(public, receipt, config):
    check({p.name for p in public.iterdir()} == {"zk-claims.json", "zk-commitment.json", "proof.bin"},
          "public file set")
    parts = [(public / f"zk-{name}.json").read_bytes() for name in ("commitment", "claims")]
    prior, claims = map(json.loads, parts)
    check(set(prior) == {"version", "field", "config", "capacity", "parameter_digest", "digest", "shape_digest"}
          and set(claims) == {"point_digest", "value_digest"} and prior["version"] == 4
          and prior["field"] == receipt["field"] and prior["capacity"] == config["capacity"]
          and prior["config"] == config["config"] and prior["parameter_digest"] == config["parameter_digest"],
          "public fields, capacity, or parameters")
    for digest in (prior["parameter_digest"], prior["digest"], prior["shape_digest"], *claims.values()):
        check(re.fullmatch("[0-9a-f]{64}", digest), "public digest")
    for raw, parsed in zip(parts, (prior, claims)):
        check(raw == json.dumps(parsed, separators=(",", ":")).encode(), "noncanonical public JSON")
    magic = b"PCB3V016"
    params = bytes([2, 64, 16, 43, 9, 11, 4, 1, 64, 16, 32, 1, 4, 3, 1, 3, 3, 32, 35, 2])
    binding = blake3(b"ParComm/Binary/collection-v4/single-packed/v16" + magic + params
                     + b"[" + b",".join(parts) + b"]").digest()
    proof = public / "proof.bin"
    size = proof.stat().st_size
    with proof.open("rb") as stream:
        header = stream.read(48)
    check(size == receipt["proof_bytes"] == receipt["wrapper"]["proof_bytes"]
          == receipt["verifier"]["proof_bytes"] > 48 and sha(proof) == receipt["proof_sha256"]
          and header == magic + binding + (size-48).to_bytes(8, "little"), "v16 proof/frame/statement binding")


def audit(ev, base, key, old):
    folder = ev / key
    info = read(folder / "result.json")
    n, w, v = (info[k] for k in ("native", "wrapper", "verifier"))
    plan = read(ev / "plans.json")["profiles"][key]["selected"]
    entry = read(ev / "expected-inputs.json")[key + "-recompute"]
    stream = read(folder / "input.json")
    check(info["field"] == old["field"] and stream["exit_code"] == 0
          and stream["sha256"] == entry["sha256"] == old["input_sha256"]
          and stream["nbytes"] == entry["active_entries"] * entry["element_bytes"], key + " input")
    cmd, ref = (read(d / key / "commands.json") for d in (ev, base))
    check(cmd["converter"] == ref["converter"], key + " conversion")
    for flag, value in (("--threads", "64"), ("--outer-version", "16"), ("--native-tree-cache-mib", "1024"),
                        ("--tree-cache-mib", "256"), ("--merged-switches", "2"), ("--field", info["field"]),
                        ("--packed-log", str(entry["packed_log"])), ("--interleave-log", "7"),
                        ("--chunk-log", "30"), ("--input", "-")):
        argv = cmd["driver"]
        check(argv.count(flag) == 1 and argv[argv.index(flag)+1] == value, key + " " + flag)
    events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
    check(all(e["case"] == key for e in events) and [e["stage"] for e in events] == [
        "describe", "native", "native-passed", "wrapper", "wrapper-passed", "verifier",
        "verifier-passed", "verified"], key + " stages")
    check(info["prover_threads"] == 64 and info["verifier_threads"] == 1
          and all(r["verified"] is True for r in (info, n, w, v))
          and all(r["zk"] is True and r["backend"] == BACKEND for r in (info, w, v)), key + " receipts")
    for phase, r in (("native", n), ("wrapper", w), ("verifier", v)):
        status, peak = map(int, (folder / (phase + ".rss")).read_text().split())
        check(status == 0 and peak == r["peak_rss_kib"] > 0, key + " resources " + phase)
        if phase != "native":
            raw = read(folder / (phase + ".json"))
            check(raw["batch_logs"] == [0, 0, 0] and raw["verified"] is True and raw["zk"] is True
                  and raw["backend"] == BACKEND and r["outer_merkle_hash"] == r["outer_fiat_shamir"]
                  == "blake3-256" and raw["fri_queries"] == 232 and raw["fri_log_inverse_rate"] == 1
                  and raw["outer_pcs"] == "masked-additive-fri-ghash128"
                  and all(raw[k] == r[k] for k in r if k != "peak_rss_kib"), key + " " + phase)
    check(n["plan"] == plan and n["merged_switches"] == w["decide_levels"] == plan["merged_switches"] == 2
          and n["native_tree_cache_limit_bytes"] == 1 << 30 and n["native_tree_cached_bytes"] == (1 << 30)-32
          and n["proof_bytes"] == plan["native_proof_bytes"] and w["control_shards"] == 1
          and w["opening_queries_and_rows"] == plan["opening_queries_and_rows"] and w["physical_port_words"] == 0
          and all(w[name + "_batches"] == 1 for name in ("hash", "product", "sum", "dot")),
          key + " operation schedule")
    config = read(base / key / "public/zk-commitment.json")
    check(config["capacity"] == read(folder / "capacity.json"), key + " capacity")
    frame(folder / "public", info, config)
    phase = read(folder / "phase_totals.json")
    check(phase["native_oracles"] == [5] and phase["native_rounds"] == [3]
          and phase["stream_mask"] == [1] and phase["merkle_cache_limit_bytes"] == [256 << 20]
          and len(phase["merkle_stream_trees"]) == 1 and phase["merkle_stream_trees"][0] > 0
          and set(phase["direct_masked_fri"]) == {1}, key + " streaming profile")
    data = [info, n, w, v, stream]
    check(all(type(x) in (int, float) and math.isfinite(x) and x >= 0
              for r in data for name, x in r.items() if name.endswith("_seconds")), key + " timing")
    native, wrap, total = n["total_prover_seconds"], w["wrapper_prover_seconds"], info["total_prover_seconds"]
    verify = v["independent_verifier_seconds"]
    ws = w["circuit_setup_seconds"] + w["zk_setup_seconds"]
    vs = v["circuit_setup_seconds"] + v["zk_setup_seconds"]
    pairs = ((native, sum(n[k] for k in ("commit_seconds", "zk_commit_seconds", "zk_bind_seconds",
                                          "opening_with_serialization_seconds"))),
             (wrap, w["witness_seconds"] + w["zk_prover_seconds"]), (total, native + wrap),
             (info["prover_setup_seconds"], n["setup_seconds"] + ws), (info["verifier_setup_seconds"], vs),
             (verify, info["independent_verifier_seconds"]), (verify, v["input_seconds"] + v["zk_verifier_seconds"]),
             (v["verifier_including_compilation_seconds"], verify + vs))
    check(min(native, wrap, verify) > 0 and all(math.isclose(a, b, abs_tol=1e-6) for a, b in pairs)
          and info["peak_rss_kib"] == max(n["peak_rss_kib"], w["peak_rss_kib"]), key + " phase totals")
    row = dict(case=key, verified=True, field=info["field"], switches=2, terminal_log=plan["terminal_log"],
               input_sha256=entry["sha256"], proof_sha256=info["proof_sha256"],
               commit_s=n["commit_seconds"], zk_commit_s=n["zk_commit_seconds"], zk_bind_s=n["zk_bind_seconds"],
               open_s=n["opening_with_serialization_seconds"], native_s=native, witness_s=w["witness_seconds"],
               zk_prove_s=w["zk_prover_seconds"], wrap_s=wrap, total_prover_s=total,
               wrap_pct=wrap*100/total, overhead_pct=wrap*100/native, inner_KiB=n["proof_bytes"]/1024,
               proof_KiB=info["proof_bytes"]/1024, verifier_s=verify, peak_RSS_GiB=info["peak_rss_kib"]/2**20,
               native_RSS_GiB=n["peak_rss_kib"]/2**20, wrap_RSS_GiB=w["peak_rss_kib"]/2**20,
               verifier_RSS_GiB=v["peak_rss_kib"]/2**20, prover_setup_s=info["prover_setup_seconds"],
               verifier_setup_s=vs, wrap_setup_s=ws, native_setup_s=n["setup_seconds"],
               circuit_setup_s=w["circuit_setup_seconds"], zk_setup_s=w["zk_setup_seconds"],
               stream_s=stream["elapsed_seconds"], input_s=n["input_seconds"], claim_s=n["claim_generation_seconds"],
               wrapper_input_s=w["input_seconds"], internal_verify_s=w["in_process_verifier_seconds"],
               wrapper_load1=events[3]["load"][0], native_tree_cached_bytes=n["native_tree_cached_bytes"],
               outer_merkle_hash=w["outer_merkle_hash"], outer_fiat_shamir=w["outer_fiat_shamir"],
               direct_masked_fri=phase["direct_masked_fri"][0])
    check(row["inner_KiB"] == old["inner_KiB"], key + " different inner size")
    for name in ("single_private_words", "native_shift_key_bytes", "native_shift_logical_refs",
                 "native_shift_total_s", "native_iop_commit_s", "native_iop_bitand_s", "native_iop_binmul_s",
                 "native_iop_intmul_s", "spartan_and_joint_pcs_s", "merkle_build_s", "merkle_rebuild_s",
                 "merkle_cached_bytes", "merkle_stream_trees", "stream_mask", "native_rounds", "native_oracles"):
        check(len(phase[name]) == 1 and math.isfinite(phase[name][0]) and phase[name][0] >= 0,
              f"{key} {name}")
        row[name] = phase[name][0]
    check(0 < row["merkle_cached_bytes"] <= 256 << 20, "invalid Merkle cache usage")
    return row


def compare(old, new):
    diff = {"case": new["case"]}
    for key in ("total_prover_s", "native_s", "commit_s", "open_s", "wrap_s", "witness_s", "zk_prove_s",
                "proof_KiB", "verifier_s", "peak_RSS_GiB", "native_RSS_GiB", "wrap_RSS_GiB",
                "prover_setup_s", "verifier_setup_s", "wrapper_load1", "single_private_words",
                "native_shift_total_s", "native_iop_commit_s", "native_iop_intmul_s", "native_iop_bitand_s",
                "spartan_and_joint_pcs_s", "merkle_build_s", "merkle_rebuild_s"):
        diff["before_" + key] = old[key]
        diff["after_" + key] = new[key]
        diff["saved_" + key] = old[key] - new[key]
    for label, key in (("prover", "total_prover_s"), ("wrap", "wrap_s"), ("native", "native_s")):
        diff[label + "_speedup"] = old[key] / new[key]
        diff[label + "_reduction_pct"] = 100 * (1 - new[key] / old[key])
    return diff


def csv_bytes(rows):
    f = io.StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue().encode()


def report(run):
    rows, pairs = [], []
    with tempfile.TemporaryDirectory(dir=run) as tmp:
        # The baseline archive includes the original public proofs and receipts.
        # Check its immutable digest before comparing with the published CSV.
        check(v10.unpack(BASE, Path(tmp)/"baseline") == BASE_SHA, "wrong baseline archive")
        ref = Path(tmp)/"baseline/evidence"
        with (BASE/"wrap_timings.csv").open(encoding="utf8", newline="") as f:
            baseline = {r["case"]: r for r in csv.DictReader(f)}
        digest = v10.unpack(run, Path(tmp))
        ev = Path(tmp)/"evidence"
        source = source_digest(run, ev)
        binary = validate_run(run, ev, ref)
        for key in CASES:
            old = v10.audit(ref, key)
            for name in ("input_sha256", "proof_sha256", "field", "wrap_s", "total_prover_s",
                         "verifier_s", "proof_KiB", "peak_RSS_GiB", "prover_setup_s", "verifier_setup_s"):
                check(str(old[name]) == baseline[key][name], "baseline " + key + " " + name)
            timers = read(ref/key/"phase_totals.json")
            for name in ("merkle_build_s", "merkle_rebuild_s"):
                old[name] = sum(timers[name])
            new = audit(ev, ref, key, old)
            rows.append(new)
            pairs.append(compare(old, new))
        summary = dict(backend=BACKEND, trials=1, all_verified=True, prover_threads=64, verifier_threads=1,
                       scope="Private ParComm 8B parameter openings with BLAKE3 and masked GHASH128 additive FRI.",
                       timing="Total prover includes native and wrap. Setup, input, claim generation and "
                              "self-check are separate. Independent verification includes proof reading.",
                       baseline="active_prefix/server-20261216", baseline_sha256=BASE_SHA,
                       source_sha256=source, binary_sha256=binary, results_sha256=digest, rows=rows)
        outputs = {"wrap_timings.csv": csv_bytes(rows), "before_vs_after.csv": csv_bytes(pairs),
                   "result_v16_wrap_8b.log": (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode()}
        for name, buf in outputs.items():
            dest = run / name
            check(not dest.is_symlink() and (not dest.exists() or dest.read_bytes() == buf),
                  f"refusing to replace {name}")
        existing = run / "evidence"
        check(not existing.is_symlink(), "unsafe existing evidence")
        if existing.exists():
            check({p.relative_to(ev): sha(p) for p in ev.rglob("*") if p.is_file()} ==
                  {p.relative_to(existing): sha(p) for p in existing.rglob("*") if p.is_file()},
                  "existing evidence differs")
        else:
            ev.rename(existing)
        for name, buf in outputs.items():
            if not (run/name).exists():
                with (run/name).open("xb") as f:
                    f.write(buf)
    for pair in pairs:
        print(f"{pair['case']} verified, wrap {pair['before_wrap_s']:.6f} -> {pair['after_wrap_s']:.6f} s, "
              f"total prover {pair['before_total_prover_s']:.6f} -> {pair['after_total_prover_s']:.6f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    report(parser.parse_args().run_directory.resolve(strict=True))
