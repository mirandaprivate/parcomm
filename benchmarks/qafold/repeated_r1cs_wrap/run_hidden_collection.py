#!/usr/bin/env python3
"""Exercise private ParComm collections with a fixed public capacity on Linux.

The verifier gets only zk-commitment.json, zk-claims.json and wrapped/proof.bin.
The other retained files are local timing and reproducibility records. Each
case uses fresh synthetic input. Use --alternate in a different output directory
to test fewer private matrices with exactly the same capacity.
"""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from export_paths import Field, canonical, require
from run_collection_wrap import CASES, SAMPLED_SHAPES, SHAPES, load, sample_matrices, save
from run_path_wrap import sha

BACKEND = "parcomm-hidden-m4-v1"


def check_claims(claims, matrices, width, shapes):
    """Evaluate the original signed matrices at their private monomial points."""
    field = Field(2 * width)

    def weights(size, coordinates):
        require(len(coordinates) == (size - 1).bit_length(), "incorrect private point dimension")
        values = [[1] + [0] * (field.degree - 1)]
        for point in coordinates:
            data = bytes(point)
            coordinate = field.candidate(data)
            require(coordinate is not None and field.encode(coordinate) == data,
                    "noncanonical private coordinate")
            values += [field.mul(x, coordinate) for x in values]
        return values[:size]

    require(len(claims) == len(shapes) == len(matrices), "incorrect private claim count")
    for (rows, cols), claim, matrix in zip(shapes, claims, matrices):
        row = weights(rows, claim["row"])
        col = weights(cols, claim["col"])
        result = [0] * field.degree
        for i, left in enumerate(row):
            for j, right in enumerate(col):
                offset = (i * cols + j) * width
                value = int.from_bytes(matrix[offset:offset + width], "little", signed=True)
                for lane, scale in enumerate(field.mul(left, right)):
                    result[lane] = (result[lane] + value * scale) % field.prime
        require(list(field.encode(result)) == claim["value"], "incorrect private evaluation")


def check_public(bundle, name, capacity, config):
    public = load(bundle / "zk-commitment.json")
    expected = load(bundle / "zk-claims.json")
    require(canonical(public) == (bundle / "zk-commitment.json").read_bytes()
            and canonical(expected) == (bundle / "zk-claims.json").read_bytes(),
            "noncanonical public encoding")
    require(set(public) == {"version", "field", "capacity", "config",
                            "parameter_digest", "digest", "shape_digest"}
            and public["version"] == 4 and public["field"] == name
            and public["capacity"] == capacity and public["config"] == config
            and set(expected) == {"point_digest", "value_digest"}, "unexpected public statement")
    digests = [public["parameter_digest"], public["digest"], public["shape_digest"],
               expected["point_digest"], expected["value_digest"]]
    require(all(isinstance(d, str) and len(d) == 64
                and all(c in "0123456789abcdef" for c in d) for d in digests)
            and len(set(digests)) == len(digests), "malformed public digests")
    native = load(bundle / "commitment.json")
    require(native["version"] == 3 and len(native["roots"]) == 1
            and bytes(native["parameter_digest"]).hex() == public["parameter_digest"]
            and native["config"] == config, "unexpected native commitment")


def measure(work, phase, threads, command, stream=None):
    # Raw native stdout / stderr and native result.json are private. GNU time
    # sees executable names and paths only. Inputs are never command arguments.
    report = work / (phase + ".time")
    proc = subprocess.run(
        ["/usr/bin/time", "-v", "-o", report, *map(str, command)],
        env=dict(os.environ, RAYON_NUM_THREADS=str(threads), LC_ALL="C"),
        input=stream, capture_output=True,
    )
    require(proc.returncode == 0, f"{phase} failed with exit code {proc.returncode}")
    stats = dict(line.strip().split(": ", 1) for line in report.read_text().splitlines() if ": " in line)
    require(stats["Exit status"] == "0", f"{phase} resource report failed")
    records = [json.loads(line) for line in proc.stdout.splitlines() if line.strip().startswith(b"{")]
    require(records and records[-1]["verified"] is True, f"{phase} verification failed")
    if phase == "native":
        require([r["stage"] for r in records if "stage" in r] == ["committed", "zk_precommit", "zk_bind"],
                "hidden commitment sequence missing")
    else:
        require(records[-1]["backend"] == BACKEND and records[-1]["zk"] is True,
                "wrong proving system")
    return records[-1], int(stats["Maximum resident set size (kbytes)"])


def timing(data, keys, rss):
    result = {key: data[key] for key in keys}
    require(all(math.isfinite(t) and t >= 0 for t in result.values()), "invalid timing")
    return dict(result, verified=True, peak_rss_kib=rss)


def native_prove(args, name, work, private, capacity):
    binary, field_name, width = CASES[name]
    start = time.perf_counter()
    shapes = [(3, 5)] if args.alternate else (SAMPLED_SHAPES if args.sampled else SHAPES)
    matrices, stream = sample_matrices(width, shapes)
    active = len(stream) // width
    description = private / "description.json"
    save(description, dict(format="parcomm-dense-bva-stream-description",
                           storage_dtype=f"i{width * 8}", shapes=shapes, stream_bytes=len(stream),
                           layout=dict(logical_entries=1 << (active - 1).bit_length())))
    save(private / "capacity.json", capacity)
    preparation = time.perf_counter() - start
    bundle = private / "native"
    config = dict(chunk_log=10, interleave_log=args.interleave_log, packed_log=args.packed_log,
                  terminal_log=args.terminal_log, query_rf_bits=100)
    _, rss = measure(work, "native", args.threads, [
        args.native_dir / binary, "prove", "--input", "-", "--description", description,
        "--output", bundle, "--threads", args.threads, "--chunk-log", 10,
        "--interleave-log", args.interleave_log, "--packed-log", args.packed_log,
        "--terminal-log", args.terminal_log, "--cache-mode", "recompute",
        "--hidden-capacity", private / "capacity.json", "--zk-precommit", args.bin,
    ], stream)
    raw = load(bundle / "result.json")
    require(raw["verified"] is True and raw["field"] == field_name
            and raw["prover_threads"] == args.threads and raw["verifier_threads"] == 1
            and raw["logical_entries"] == 1 << capacity["logical_log"]
            and raw["matrix_count"] == len(shapes) and raw["active_entries"] == active
            and raw["root_bytes"] == 32 and raw["prover_profile"]["native_openings"] == 1
            and raw["verifier_profile"]["authenticated_roots"] == 1
            and raw["proof_bytes"] == (bundle / "proof.bin").stat().st_size,
            "unexpected private benchmark parameters")
    check_public(bundle, name, capacity, config)
    check_claims(load(bundle / "claims.json"), matrices, width, shapes)
    result = timing(raw, ("setup_seconds", "input_seconds", "commit_seconds", "zk_commit_seconds",
                          "claim_generation_seconds", "zk_bind_seconds",
                          "opening_with_serialization_seconds", "total_prover_seconds"), rss)
    result["fixture_preparation_seconds"] = preparation
    require(math.isclose(result["total_prover_seconds"], sum(result[k] for k in (
        "commit_seconds", "zk_commit_seconds", "zk_bind_seconds", "opening_with_serialization_seconds"
    ))), "native proving time must include all commitments")
    save(work / "native.json", result)
    for filename in ("zk-commitment.json", "zk-claims.json"):
        shutil.copyfile(bundle / filename, work / filename)
    return result


def check_proof(bundle, proof):
    # A simple raw-data regression check. Privacy also depends on the ZK protocol.
    encoded = proof.read_bytes()
    secrets = [bytes(load(bundle / "commitment.json")["roots"][0]),
               (bundle / "private-salt").read_bytes(), (bundle / "proof.bin").read_bytes()]
    for claim in load(bundle / "claims.json"):
        secrets.extend(bytes(x) for x in (*claim["row"], *claim["col"], claim["value"]) if any(x))
    require(all(s not in encoded for s in secrets), "private input found in outer proof")


def negative_cases(exe, prior, claims, proof):
    rejected = []
    with tempfile.TemporaryDirectory(prefix="hidden-negative-") as tmp:
        altered = Path(tmp) / "altered"
        for case in ("digest", "shape_digest", "point_digest", "value_digest",
                     "proof", "trailing", "capacity", "shapes", "point", "value"):
            files = [prior, claims, proof]
            if case in ("proof", "trailing"):
                data = bytearray(proof.read_bytes())
                if case == "proof":
                    data[len(data) // 2] ^= 1
                else:
                    data.append(0)
                altered.write_bytes(data)
                files[2] = altered
            else:
                index = int(case in ("point_digest", "value_digest", "point", "value"))
                changed = load(files[index])
                if case == "capacity":
                    changed["capacity"]["slots"] = 0
                elif case in ("shapes", "point", "value"):
                    changed[case] = []
                else:
                    old = changed[case]
                    changed[case] = f"{int(old[0], 16) ^ 1:x}" + old[1:]
                altered.write_bytes(canonical(changed))
                if case.endswith("digest"):
                    require(len(altered.read_bytes()) == files[index].stat().st_size
                            and sum(x != y for x, y in zip(altered.read_bytes(), files[index].read_bytes())) == 1,
                            "digest mutation must preserve canonical outer framing")
                files[index] = altered
            proc = subprocess.run([exe, "verify-hidden", *files],
                                  env=dict(os.environ, RAYON_NUM_THREADS="1"),
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            require(proc.returncode == 1 and "Error:" in proc.stdout and "panicked" not in proc.stdout
                    and '"verified":true' not in proc.stdout.replace(" ", "") and "verified=true" not in proc.stdout,
                    f"verifier did not cleanly reject {case}")
            if case.endswith("digest"):
                require(not any(msg in proc.stdout.lower() for msg in
                                ("at line ", "noncanonical", "unknown field", "invalid type", "invalid hex")),
                        f"{case} failed parsing instead of verification")
            rejected.append(case)
    return rejected


def run_case(args, name, capacity):
    work = args.out / name
    work.mkdir()
    prior, claims, proof = work / "zk-commitment.json", work / "zk-claims.json", work / "wrapped/proof.bin"
    with tempfile.TemporaryDirectory(prefix="parcomm-hidden-") as tmp:
        private = Path(tmp)
        native = native_prove(args, name, work, private, capacity)
        bundle, staging = private / "native", private / "wrapped"
        before = sha(prior), sha(claims)
        print(name, "private native opening verified, wrapping", flush=True)
        raw, rss = measure(work, "wrapper", args.threads, [
            args.bin, "prove-hidden", bundle, prior, claims, bundle / "private-salt", staging,
        ])
        require(raw == load(staging / "metrics.json") and (sha(prior), sha(claims)) == before,
                "inconsistent wrapper output or changed statement")
        require(raw["extension_products"] > 0 and raw["blake3_compressions"] > 0,
                "missing repeated operations")
        if args.sampled:
            queries, rows = raw["opening_queries_and_rows"][0]
            require(0 < queries < rows and raw["decide_levels"] > 0, "missing sampled Merkle opening")
        wrapped = staging / "proof.bin"
        require(not wrapped.is_symlink() and wrapped.stat().st_size == raw["proof_bytes"] > 0,
                "invalid proof output")
        check_proof(bundle, wrapped)
        outer = timing(raw, ("input_seconds", "circuit_setup_seconds", "zk_setup_seconds",
                             "witness_seconds", "zk_prover_seconds", "wrapper_prover_seconds",
                             "in_process_verifier_seconds"), rss)
        outer.update(backend=BACKEND, zk=True, proof_bytes=raw["proof_bytes"])
        # Schedule sizes depend only on the public capacity and verifier build.
        for key in ("blake3_compressions", "extension_products", "opening_queries_and_rows",
                    "decide_levels", "hash_batches", "product_batches", "modular_sums",
                    "logical_port_words", "physical_port_words", "sum_batches"):
            if key in raw:
                outer[key] = raw[key]
        proof.parent.mkdir()
        shutil.copyfile(wrapped, proof)
        save(proof.parent / "metrics.json", outer)
        proof_hash = sha(proof)
    require(not private.exists(), "private bundle still exists")
    raw, rss = measure(work, "verifier", 1, [args.bin, "verify-hidden", prior, claims, proof])
    require(raw["proof_bytes"] == outer["proof_bytes"] and proof_hash == sha(proof)
            and before == (sha(prior), sha(claims)), "public artifacts changed")
    verify = timing(raw, ("input_seconds", "circuit_setup_seconds", "zk_setup_seconds",
                          "zk_verifier_seconds", "independent_verifier_seconds",
                          "verifier_including_compilation_seconds"), rss)
    verify.update(backend=BACKEND, zk=True, proof_bytes=raw["proof_bytes"])
    save(work / "verification.json", verify)
    total = native["total_prover_seconds"] + outer["wrapper_prover_seconds"]
    setup = native["setup_seconds"] + outer["circuit_setup_seconds"] + outer["zk_setup_seconds"]
    record = dict(
        field=name, scope="fresh synthetic ParComm opening with private shapes, points and evaluations",
        prior_sha256=before[0], claims_sha256=before[1], proof_sha256=proof_hash,
        native=native, wrapper=outer, verifier=verify, total_prover_seconds=total,
        proof_bytes=outer["proof_bytes"], prover_including_compilation_seconds=total + setup,
        verifier_including_compilation_seconds=verify["verifier_including_compilation_seconds"],
        independent_verifier_seconds=verify["independent_verifier_seconds"],
        prover_setup_seconds=setup, verifier_setup_seconds=verify["circuit_setup_seconds"] + verify["zk_setup_seconds"],
        peak_rss_kib=max(native["peak_rss_kib"], outer["peak_rss_kib"]),
    )
    print(name, total, record["proof_bytes"], record["independent_verifier_seconds"],
          record["peak_rss_kib"], flush=True)
    record["rejected"] = negative_cases(args.bin, prior, claims, proof) if args.negative else []
    save(work / "result.json", record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("--native-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--sampled", action="store_true")
    parser.add_argument("--alternate", action="store_true")
    parser.add_argument("--negative", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--interleave-log", type=int, choices=range(1, 8), default=1)
    parser.add_argument("--packed-log", type=int, choices=range(1, 7), default=4)
    parser.add_argument("--terminal-log", type=int, choices=range(1, 17), default=7)
    args = parser.parse_args()
    args.bin = args.bin.resolve(strict=True)
    args.native_dir = args.native_dir.resolve(strict=True)
    args.out = args.out.resolve()
    require(args.threads > 0, "threads must be positive")
    names = [args.case] if args.case else list(CASES)
    binaries = [args.bin] + [args.native_dir / CASES[name][0] for name in names]
    require(all(p.is_file() and os.access(p, os.X_OK) for p in binaries), "missing executable")
    capacity = dict(slots=2, dimension_log=7 if args.sampled else 5,
                    logical_log=13 if args.sampled else 10, max_entries=7200 if args.sampled else 900)
    os.umask(0o077)
    args.out.mkdir(parents=True, exist_ok=False)
    scripts = ("run_hidden_collection.py", "run_collection_wrap.py", "run_path_wrap.py", "export_paths.py")
    save(args.out / "setup.json", dict(
        prover_threads=args.threads, verifier_threads=1, cases=names, capacity=capacity,
        packed_log=args.packed_log, interleave_log=args.interleave_log, terminal_log=args.terminal_log,
        binaries_sha256={str(p): sha(p) for p in binaries},
        scripts_sha256={name: sha(Path(__file__).with_name(name)) for name in scripts},
    ))
    results = []
    for name in names:
        results.append(run_case(args, name, capacity))
        save(args.out / "summary.json", results)
    print("ALL_REQUESTED_HIDDEN_COLLECTION_WRAPS_VERIFIED")


if __name__ == "__main__":
    main()
