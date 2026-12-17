"""Audit an exported v10 run locally. Never executes the binaries in the archive."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import tarfile
import tempfile

CASES = ("8b8", "8b16", "70b8", "70b16")
BACKEND = "parcomm-single-packed-v10"
SOURCE = "5359b2bf22ce8c58fc06d97edd1cd76d68df562f764686d95614b0b0c1d93eb9"
# The two files come from the unchanged, pinned v7 base archive.
PLANS = "77faf6082305a81676821b8b988cbac4e390246335443dfe416b70cdc77a1093"
INPUTS = "6f7c91a0bdf151a4a52f067b4953c4a6295b49f80747bb6f9da2b1f3a19734e7"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hashes(path):
    out = {}
    for line in path.read_text().splitlines():
        digest, name = line.split("  ", 1)
        name = name.removeprefix("./")
        check(re.fullmatch("[0-9a-f]{64}", digest) and name and name not in out, f"invalid {path}")
        out[name] = digest
    return out


def unpack(folder, staging):
    archive = folder / "results.tar"
    check(archive.stat().st_size <= 1 << 30, "oversized archive")
    digest = sha(archive)
    check(hashes(folder / "results.sha256") == {"results.tar": digest}, "archive digest")
    seen = set()
    remaining = 1 << 30
    with tarfile.open(archive, "r:") as tf:
        for item in tf:
            name = item.name
            remaining -= item.size
            check((item.isdir() or item.isreg()) and item.sparse is None
                  and 0 <= item.size and remaining >= 0 and len(seen) < 512
                  and re.fullmatch(r"evidence(?:/[A-Za-z0-9_][A-Za-z0-9_.-]*)*", name)
                  and not any(x.endswith(".") or PureWindowsPath(x).is_reserved()
                              for x in name.split("/"))
                  and name.lower() not in seen, f"unsafe archive entry {name!r}")
            seen.add(name.lower())
            target = staging / name
            if item.isdir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with tf.extractfile(item) as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
                check(target.stat().st_size == item.size, f"truncated {name}")
    ev = staging / "evidence"
    manifest = ev / "artifacts.sha256"
    # Never use archive-supplied checksum paths to open files.
    actual = {p.relative_to(ev).as_posix(): sha(p) for p in ev.rglob("*")
              if p.is_file() and p != manifest}
    check(hashes(manifest) == actual, "artifact hashes or file set")
    return digest


def validate_run(folder, ev, partial):
    check(sha(folder / "shift-four.tar.gz") == SOURCE, "wrong source overlay")
    with tarfile.open(folder / "shift-four.tar.gz", "r:gz") as tf:
        manifest = tf.extractfile("./manifest.sha256").read()
    check(manifest == (folder / "manifest.sha256").read_bytes()
          == (ev / "manifest.sha256").read_bytes(), "source manifest")
    source = hashes(ev / "manifest.sha256")
    for name in ("source.sha256", "native.sha256", "public.sha256", "converters.sha256"):
        check(sha(ev / name) == source[name], name)
    check(sha(ev / "expected-inputs.json") == INPUTS and sha(ev / "plans.json") == PLANS,
          "input or plan manifest")
    binaries = hashes(ev / "binaries.sha256")
    native = hashes(ev / "native.sha256")
    check(set(binaries) == set(native) | {"tree/target/release/model_zk", "tree/target/release/capacity_check"}
          and native.items() <= binaries.items(), "binary manifest")
    check("Matched G" in (ev / "build.log").read_text() and
          "64 passed; 0 failed" in (ev / "tests.log").read_text(), "build or differential tests")
    smoke = (ev / "smoke.log").read_text()
    for field in ("f65521-ext8", "koalabear-ext4"):
        check(smoke.count(f"{field} {BACKEND} verified ") == 1, f"smoke {field}")
    options = (ev / "options.txt").read_text().splitlines()
    check("PARCOMM_OUTER_TREE_CACHE_BYTES=268435456" in options
          and "PARCOMM_OUTER_CHIP_PROFILE=1" in options, "cache/profile")
    code = (folder / "exit.status").read_text().strip()
    run = (folder / "run.log").read_text().strip()
    runner = (ev / "runner.log").read_text().strip()
    check(run == runner + ("\nALL_REQUESTED_CASES_VERIFIED" if code == "0" else ""), "run log")
    check(code == "0" or (partial and code == "1"), "failed run (use --partial for completed cases)")
    timeline = (ev / "timeline").read_text()
    done = [key for key in CASES if f" finish {key} code=0\n" in timeline]
    check((code == "0") == (len(done) == len(CASES)), "inconsistent exit status")
    check({f.parent.name for f in ev.glob("*/result.json")} == set(done), "inconsistent result set")
    for key in done:
        capacity = (ev / f"capacity-{key}.log").read_text()
        check("CAPACITY_OK" in capacity and "Exit status: 0" in capacity
              and timeline.count(f" start {key}\n") == timeline.count(f" finish {key} code=") == 1,
              f"{key} capacity or run count")
    return done


def audit(ev, key):
    folder = ev / key
    profile = read(ev / "plans.json")["profiles"][key]
    plan, capacity = profile["selected"], profile["capacity"]
    entry = read(ev / "expected-inputs.json")[key + "-recompute"]
    stream = read(folder / "input.json")
    check(stream["exit_code"] == 0 and stream["sha256"] == entry["sha256"]
          and stream["nbytes"] == entry["active_entries"] * entry["element_bytes"], f"{key} input")
    events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
    check(all(e["case"] == key for e in events) and [e["stage"] for e in events] ==
          ["describe", "native", "native-passed", "wrapper", "wrapper-passed", "verifier",
           "verifier-passed", "verified"], f"{key} stages")
    data = read(folder / "result.json")
    n, w, v = (data[name] for name in ("native", "wrapper", "verifier"))
    check(data["prover_threads"] == 64 and data["verifier_threads"] == 1
          and all(x["zk"] is True and x["backend"] == BACKEND for x in (data, w, v))
          and all(x["verified"] is True for x in (data, n, w, v)), f"{key} verification")
    for phase, record in (("native", n), ("wrapper", w), ("verifier", v)):
        status, rss = map(int, (folder / (phase + ".rss")).read_text().split())
        check(status == 0 and rss == record["peak_rss_kib"] > 0, f"{key} {phase} resources")
        check(all(math.isfinite(val) and val >= 0 for k, val in record.items()
                  if k.endswith("_seconds")), f"{key} invalid timing")
        if phase != "native":
            raw = read(folder / (phase + ".json"))
            check(raw["batch_logs"] == [0, 0, 0] and all(raw[k] == record[k] for k in record if k != "peak_rss_kib"),
                  f"{key} {phase} receipt")
    check(n["plan"] == plan and n["proof_bytes"] == plan["native_proof_bytes"]
          and plan["merged_switches"] == n["merged_switches"] == w["decide_levels"] == 2
          and w["opening_queries_and_rows"] == plan["opening_queries_and_rows"]
          and w["physical_port_words"] == 0 and w["control_shards"] == 1
          and all(x["outer_pcs"] == "masked-additive-fri-ghash128" and x["fri_queries"] == 232
                  and x["fri_log_inverse_rate"] == 1 for x in (v, w)), f"{key} proof policy")
    public = folder / "public"
    prior, claims = read(public / "zk-commitment.json"), read(public / "zk-claims.json")
    check(set(p.name for p in public.iterdir()) == {"proof.bin", "zk-commitment.json", "zk-claims.json"}
          and set(claims) == {"point_digest", "value_digest"}
          and set(prior) == {"version", "field", "config", "capacity", "parameter_digest", "digest", "shape_digest"}
          and prior["version"] == 4 and prior["field"] == data["field"] == plan["field"]
          and prior["capacity"] == capacity == read(folder / "capacity.json")
          and prior["config"] == dict(chunk_log=30, packed_log=entry["packed_log"], interleave_log=7,
                                      merged_switches=2, query_rf_bits=100, terminal_log=plan["terminal_log"]),
          f"{key} public statement")
    proof = public / "proof.bin"
    size = proof.stat().st_size
    with proof.open("rb") as f:
        header = f.read(48)
    check(size == data["proof_bytes"] == w["proof_bytes"] == v["proof_bytes"] > 48
          and header[:8] == b"PCB3V010" and int.from_bytes(header[40:48], "little") == size - 48
          and sha(proof) == data["proof_sha256"], f"{key} proof size, version or hash")

    native = n["total_prover_seconds"]
    wrap = w["wrapper_prover_seconds"]
    total = data["total_prover_seconds"]
    verify = data["independent_verifier_seconds"]
    ws = w["circuit_setup_seconds"] + w["zk_setup_seconds"]
    vs = v["circuit_setup_seconds"] + v["zk_setup_seconds"]
    pairs = ((native, sum(n[k] for k in ("commit_seconds", "zk_commit_seconds", "zk_bind_seconds",
                                         "opening_with_serialization_seconds"))),
             (wrap, w["witness_seconds"] + w["zk_prover_seconds"]), (total, native + wrap),
             (data["prover_setup_seconds"], n["setup_seconds"] + ws),
             (data["verifier_setup_seconds"], vs), (verify, v["independent_verifier_seconds"]),
             (verify, v["input_seconds"] + v["zk_verifier_seconds"]),
             (v["verifier_including_compilation_seconds"], verify + vs))
    check(min(native, wrap, verify) > 0 and all(math.isclose(a, b, abs_tol=1e-6) for a, b in pairs)
          and data["peak_rss_kib"] == max(n["peak_rss_kib"], w["peak_rss_kib"]), f"{key} totals")
    profile = read(folder / "phase_totals.json")
    check(profile["native_oracles"] == [5] and len(profile["native_shift_key_bytes"]) == 1
          and profile["native_shift_key_bytes"][0] > 0, f"{key} oracle/shift profile")
    row = dict(case=key, verified=True, field=data["field"], switches=2, terminal_log=plan["terminal_log"],
               input_sha256=entry["sha256"], proof_sha256=data["proof_sha256"],
               commit_s=n["commit_seconds"], zk_commit_s=n["zk_commit_seconds"], zk_bind_s=n["zk_bind_seconds"],
               open_s=n["opening_with_serialization_seconds"], native_s=native,
               witness_s=w["witness_seconds"], zk_prove_s=w["zk_prover_seconds"], wrap_s=wrap,
               total_prover_s=total, wrap_pct=wrap * 100 / total, overhead_pct=wrap * 100 / native,
               inner_KiB=n["proof_bytes"] / 1024, proof_KiB=size / 1024, verifier_s=verify,
               peak_RSS_GiB=data["peak_rss_kib"] / 2**20, native_RSS_GiB=n["peak_rss_kib"] / 2**20,
               wrap_RSS_GiB=w["peak_rss_kib"] / 2**20, verifier_RSS_GiB=v["peak_rss_kib"] / 2**20,
               prover_setup_s=data["prover_setup_seconds"], verifier_setup_s=vs, wrap_setup_s=ws,
               native_setup_s=n["setup_seconds"], circuit_setup_s=w["circuit_setup_seconds"],
               zk_setup_s=w["zk_setup_seconds"], stream_s=stream["elapsed_seconds"],
               input_s=n["input_seconds"], claim_s=n["claim_generation_seconds"],
               wrapper_input_s=w["input_seconds"], internal_verify_s=w["in_process_verifier_seconds"],
               wrapper_load1=events[3]["load"][0])
    for name in ("single_private_words", "native_shift_key_bytes", "native_shift_logical_refs",
                 "native_shift_total_s", "native_iop_commit_s", "native_iop_bitand_s",
                 "native_iop_binmul_s", "native_iop_intmul_s", "spartan_and_joint_pcs_s"):
        row[name] = sum(profile[name]) if name in profile else None
    return row


def report(folder, partial):
    csv_path, log = folder / "wrap_timings.csv", folder / "result_v10_wrap_4scenarios.log"
    for path in (folder / "evidence", csv_path, log):
        check(not os.path.lexists(path), f"refusing to overwrite {path}")
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        digest = unpack(folder, Path(tmp))
        ev = Path(tmp) / "evidence"
        done = validate_run(folder, ev, partial)
        rows = [audit(ev, key) for key in done]
        summary = dict(
            scope="Private ParComm with QAFold, BLAKE3, v10 single binary reduction and masked additive "
                  "FRI over GHASH128. CPU, 64 prover threads, one independent verifier, one run per case.",
            timing="Prover = native + witness + ZK prove. Setup, input, claim generation and internal "
                   "verification excluded. Independent verification includes proof input. Peak RSS is "
                   "the larger of native and wrapper process peaks. Stream and input can overlap.",
            source_package_sha256=SOURCE, results_sha256=digest, all_verified=len(done) == len(CASES),
            unverified=[key for key in CASES if key not in done], rows=rows)
        serialized = json.dumps(summary, indent=2, allow_nan=False)
        ev.rename(folder / "evidence")
    with csv_path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0] if rows else ["case", "verified"])
        writer.writeheader()
        writer.writerows(rows)
    with log.open("x") as stream:
        stream.write(serialized + "\n")
    print(f"{len(rows)} / {len(CASES)} verified, {log}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--partial", action="store_true", help="allow archived runs with exit code 1")
    opts = parser.parse_args()
    report(opts.folder.resolve(strict=True), opts.partial)
