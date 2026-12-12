#!/usr/bin/env python3
"""Run fresh two-matrix ParComm v3 openings and independently verify their ZK wrappers.

Use Linux (including WSL) with GNU time. The verifier receives only the salted
commitment, public matrix evaluations and outer proof. Matrix values are
sampled anew for each run. This is a small integration benchmark, not Llama.
"""
import argparse
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import tempfile
import time

from export_paths import Field, digest, frame, require, u64
from run_path_wrap import sha

CASES = {
    "f65521-ext8": ("parcomm-qafold", "F65521/F65521^8", 1),
    "koalabear-ext4": ("parcomm-qafold-koalabear-8b", "KoalaBear/KoalaBear^4", 2),
}
# The four-interval cap rounds the last three rows of the first matrix up
# to four. The 559 bucket entries include 17 zeros, before the zero suffix.
SHAPES = [(31, 17), (3, 5)]
SAMPLED_SHAPES = [(127, 49), (3, 5)]
INTERVALS = {31: [16, 8, 4, 4], 17: [16, 1], 3: [2, 1], 5: [4, 1],
             127: [64, 32, 16, 16], 49: [32, 16, 1]}


def load(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def sample_matrices(width, shapes):
    matrices, buckets = [], []
    for index, (rows, cols) in enumerate(shapes):
        matrix = secrets.token_bytes(rows * cols * width)
        matrices.append(matrix)
        top = 0
        for height in INTERVALS[rows]:
            left = 0
            for length in INTERVALS[cols]:
                block = bytearray(height * length * width)
                for offset in range(min(height, rows - top)):
                    start = ((top + offset) * cols + left) * width
                    count = length * width
                    block[offset * count:(offset + 1) * count] = matrix[start:start + count]
                buckets.append((-len(block), index, top, left, block))
                left += length
            top += height
    stream = b"".join(item[-1] for item in sorted(buckets))
    require(len(stream) % width == 0, "invalid stream length")
    return matrices, stream


def check_claims(prior_bytes, claims, matrices, width, shapes):
    """Replay benchmark-points-zk, then evaluate monomials on the original matrices."""
    field = Field(2 * width)
    state = digest(digest(field.public) + frame(b"benchmark-points-zk", prior_bytes))
    counter = 0

    def weights(label, size, given):
        nonlocal counter, state
        points = []
        values = [[1] + [0] * (field.degree - 1)]
        while len(values) < size:
            state = digest(state + frame(label, u64(counter)))
            counter += 1
            point = field.candidate(state[:16])
            if point is not None:
                points.append(list(field.encode(point)))
                values += [field.mul(x, point) for x in values]
        require(given == points, "benchmark points do not follow the prior commitment")
        return values[:size]

    require(len(claims) == len(shapes), "wrong claim count")
    for (rows, cols), claim, matrix in zip(shapes, claims, matrices):
        row = weights(b"row", rows, claim["row"])
        col = weights(b"col", cols, claim["col"])
        result = [0] * field.degree
        for i, left in enumerate(row):
            for j, right in enumerate(col):
                offset = (i * cols + j) * width
                value = int.from_bytes(matrix[offset:offset + width], "little", signed=True)
                for lane, scale in enumerate(field.mul(left, right)):
                    result[lane] = (result[lane] + value * scale) % field.prime
        require(list(field.encode(result)) == claim["value"], "incorrect matrix evaluation")


def measure(work, phase, threads, command, stream=None):
    report = work / (phase + ".time")
    proc = subprocess.run(
        ["/usr/bin/time", "-v", "-o", report, *map(str, command)],
        env=dict(os.environ, RAYON_NUM_THREADS=str(threads), LC_ALL="C"),
        input=stream, capture_output=True,
    )
    # Never retain the raw native stdout, which may contain input and proof hashes.
    if phase != "native":
        (work / (phase + ".log")).write_bytes(proc.stderr)
    if proc.returncode:
        raise RuntimeError(f"{phase} failed ({proc.returncode}): {proc.stderr.decode(errors='replace')[-1200:]}")
    stats = dict(line.strip().split(": ", 1) for line in report.read_text().splitlines() if ": " in line)
    require(stats["Exit status"] == "0", f"{phase} resource report failed")
    records = [json.loads(line) for line in proc.stdout.splitlines() if line.strip().startswith(b"{")]
    if phase == "native":
        require([r.get("stage") for r in records if "stage" in r] == ["committed", "zk_precommit"],
                "missing precommit before claim generation")
        result = {k: v for k, v in records[-1].items() if k.endswith("_seconds") or k in (
            "field", "verified", "active_entries", "logical_entries", "bucket_count",
            "matrix_count", "prover_threads", "verifier_threads", "root_bytes", "proof_bytes",
            "prover_profile", "verifier_profile")}
    elif phase == "wrapper":
        result = load(work / "wrapped/metrics.json")
        require(json.loads(proc.stdout) == result, "inconsistent CLI and file outputs")
    else:
        require(bool(records), "missing independent verifier JSON")
        result = json.loads(proc.stdout)
    if phase != "native":
        require(result["backend"] == "parcomm-v3-m4-joint-v1", "incorrect proving system")
    result["peak_rss_kib"] = int(stats["Maximum resident set size (kbytes)"])
    return result


def native_prove(args, name, work, private):
    binary, tag, width = CASES[name]
    start = time.perf_counter()
    shapes = SAMPLED_SHAPES if args.sampled else SHAPES
    active, logical, buckets = (6287, 8192, 16) if args.sampled else (559, 1024, 12)
    matrices, stream = sample_matrices(width, shapes)
    require(len(stream) == active * width, "unexpected fixture layout")
    description = private / "description.json"
    save(description, dict(format="parcomm-dense-bva-stream-description",
                           storage_dtype=f"i{width * 8}", shapes=shapes, stream_bytes=len(stream),
                           layout=dict(logical_entries=logical)))
    preparation = time.perf_counter() - start
    native = private / "native"
    result = measure(work, "native", args.threads, [
        args.native_dir / binary, "prove", "--input", "-", "--description", description,
        "--output", native, "--threads", args.threads, "--chunk-log", 10,
        "--interleave-log", args.interleave_log, "--packed-log", args.packed_log,
        "--terminal-log", args.terminal_log, "--cache-mode", "recompute",
        "--zk-precommit", args.bin,
    ], stream)
    result["fixture_preparation_seconds"] = preparation
    require(result["verified"] is True and result["field"] == tag
            and result["prover_threads"] == args.threads and result["verifier_threads"] == 1
            and result["logical_entries"] == logical and result["active_entries"] == active
            and result["matrix_count"] == 2 and result["bucket_count"] == buckets
            and result["root_bytes"] == 32 and result["prover_profile"]["native_openings"] == 1
            and result["verifier_profile"]["authenticated_roots"] == 1
            and result["proof_bytes"] == (native / "proof.bin").stat().st_size,
            "unexpected native benchmark parameters")
    statement = load(native / "commitment.json")
    prior = load(native / "zk-commitment.json")
    salt = (native / "private-salt").read_bytes()
    require(statement["version"] == 3 and len(statement["roots"]) == 1 and len(salt) == 32,
            "expected one private v3 root and a fresh 32-byte salt")
    root = bytes(statement["roots"][0])
    expected = digest(frame(b"domain", b"parcomm/qafold/binary-wrap/hiding/v1")
                      + frame(b"root", root) + frame(b"salt", salt))
    require(prior["field"] == name and bytes(prior["digest"]) == expected
            and prior["config"] == dict(chunk_log=10, interleave_log=args.interleave_log,
                                        packed_log=args.packed_log, terminal_log=args.terminal_log,
                                        query_rf_bits=100)
            and prior["shapes"] == [dict(rows=m, cols=n) for m, n in shapes]
            and all(prior[key] == statement[key] for key in ("config", "shapes", "parameter_digest"))
            and set(prior) == {"field", "digest", "config", "shapes", "parameter_digest"},
            "incorrect salted prior or public configuration")
    check_claims((native / "zk-commitment.json").read_bytes(), load(native / "claims.json"),
                 matrices, width, shapes)
    shutil.copyfile(native / "zk-commitment.json", work / "commitment.json")
    shutil.copyfile(native / "claims.json", work / "claims.json")
    save(work / "native.json", result)
    return result


def negative_cases(exe, prior, claims, proof):
    rejected = []
    with tempfile.TemporaryDirectory(prefix="collection-negative-") as tmp:
        altered = Path(tmp) / "altered"
        for case in ("commitment", "point", "value", "omission", "proof", "trailing"):
            files = [prior, claims, proof]
            if case == "commitment":
                expected = load(prior)
                expected["digest"][0] ^= 1
                save(altered, expected)
                files[0] = altered
            elif case in ("point", "value", "omission"):
                changed = load(claims)
                if case == "omission":
                    changed.pop()
                else:
                    scalar = changed[0]["row"][0] if case == "point" else changed[-1]["value"]
                    # Keep the changed scalar canonical in both extension fields.
                    scalar[:] = [int(not any(scalar))] + [0] * 15
                save(altered, changed)
                files[1] = altered
            else:
                shutil.copyfile(proof, altered)
                with altered.open("r+b") as data:
                    if case == "proof":
                        # Corrupt payload bytes, leaving any framing header intact.
                        data.seek(proof.stat().st_size // 2)
                        byte = data.read(1)[0]
                        data.seek(-1, os.SEEK_CUR)
                        data.write(bytes([byte ^ 1]))
                    else:
                        data.seek(0, os.SEEK_END)
                        data.write(b"\0")
                files[2] = altered
            proc = subprocess.run([exe, "verify", *files], env=dict(os.environ, RAYON_NUM_THREADS="1"),
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            require(proc.returncode == 1 and "Error:" in proc.stdout and "panicked" not in proc.stdout
                    and '"verified":true' not in proc.stdout.replace(" ", "") and "verified=true" not in proc.stdout,
                    f"unexpected verifier response for {case}: {proc.stdout[-400:]}")
            rejected.append(case)
    return rejected


def run_case(args, name):
    work = args.out / name
    work.mkdir()
    prior, claims, proof = work / "commitment.json", work / "claims.json", work / "wrapped/proof.bin"
    with tempfile.TemporaryDirectory(prefix="parcomm-native-") as tmp:
        private = Path(tmp)
        native = native_prove(args, name, work, private)
        before = sha(prior), sha(claims)
        print(name, "native verified, wrapping", native["proof_bytes"], "bytes", flush=True)
        bundle = private / "native"
        outer = measure(work, "wrapper", args.threads, [
            args.bin, "prove", bundle, prior, claims, bundle / "private-salt", proof.parent,
        ])
        require(outer["zk"] is True and outer["verified"] is True and (sha(prior), sha(claims)) == before,
                "outer prover failed or changed the expected public inputs")
        require(outer["extension_products"] > 0 and outer["blake2s_compressions"] > 0,
                "missing operation batches")
        if args.sampled:
            queries, rows = outer["opening_queries_and_rows"][0]
            require(0 < queries < rows and outer["decide_levels"] > 0,
                    "test requires sampled Merkle paths and recursive Decide")
        require(proof.stat().st_size == outer["proof_bytes"] > 0, "wrong proof size")
        require(set(p.name for p in proof.parent.iterdir()) == {"metrics.json", "proof.bin"}
                and not any(p.is_symlink() for p in proof.parent.iterdir()), "unexpected proof output")
        encoded = proof.read_bytes()
        require(all(secret not in encoded for secret in (
            bytes(load(bundle / "commitment.json")["roots"][0]),
            (bundle / "private-salt").read_bytes(), (bundle / "proof.bin").read_bytes())),
            "raw private data in proof")
        del encoded
    require(not private.exists(), "native private bundle still exists")
    verify = measure(work, "verifier", 1, [args.bin, "verify", prior, claims, proof])
    require(verify["verified"] is True and verify["zk"] is True
            and verify["proof_bytes"] == outer["proof_bytes"] and before == (sha(prior), sha(claims)),
            "independent verifier failed or public inputs changed")
    save(work / "verification.json", verify)
    total = (native["commit_seconds"] + native["zk_commit_seconds"]
             + native["opening_with_serialization_seconds"] + outer["wrapper_prover_seconds"])
    record = dict(
        field=name, scope="fresh synthetic v3 collection, public shapes, points and values",
        prior_sha256=before[0], claims_sha256=before[1], proof_sha256=sha(proof),
        native=native, wrapper=outer, verifier=verify,
        total_prover_seconds=total, proof_bytes=outer["proof_bytes"],
        prover_including_compilation_seconds=total + outer["circuit_setup_seconds"] + outer["zk_setup_seconds"],
        verifier_including_compilation_seconds=verify["verifier_including_compilation_seconds"],
        independent_verifier_seconds=verify["independent_verifier_seconds"],
        prover_setup_seconds=native["setup_seconds"] + outer["circuit_setup_seconds"] + outer["zk_setup_seconds"],
        verifier_setup_seconds=verify["circuit_setup_seconds"] + verify["zk_setup_seconds"],
        peak_rss_kib=max(native["peak_rss_kib"], outer["peak_rss_kib"]),
    )
    print(name, total, record["proof_bytes"], record["independent_verifier_seconds"],
          record["peak_rss_kib"], flush=True)
    record["rejected"] = negative_cases(args.bin, prior, claims, proof)
    save(work / "result.json", record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("--native-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--field", choices=CASES)
    parser.add_argument("--sampled", action="store_true", help="require partial Merkle openings and recursive Decide")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--interleave-log", type=int, choices=range(1, 8), default=1)
    parser.add_argument("--packed-log", type=int, choices=range(1, 7), default=1)
    parser.add_argument("--terminal-log", type=int, choices=range(1, 17), default=4)
    args = parser.parse_args()
    args.bin = args.bin.resolve(strict=True)
    args.native_dir = args.native_dir.resolve(strict=True)
    args.out = args.out.resolve()
    require(args.threads > 0, "threads must be positive")
    names = [args.field] if args.field else list(CASES)
    binaries = [args.bin] + [args.native_dir / CASES[name][0] for name in names]
    require(all(p.is_file() and os.access(p, os.X_OK) for p in binaries), "missing executable")
    os.umask(0o077)
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out / "setup.json", dict(
        prover_threads=args.threads, verifier_threads=1, cases=names, sampled=args.sampled,
        packed_log=args.packed_log, interleave_log=args.interleave_log, terminal_log=args.terminal_log,
        binaries_sha256={str(p): sha(p) for p in binaries},
        scripts_sha256={p.name: sha(p) for p in (Path(__file__), Path(__file__).with_name("export_paths.py"),
                                                Path(__file__).with_name("run_path_wrap.py"))},
    ))
    results = []
    for name in names:
        results.append(run_case(args, name))
        save(args.out / "summary.json", results)
    print("ALL_REQUESTED_COLLECTION_WRAPS_VERIFIED")


if __name__ == "__main__":
    main()
