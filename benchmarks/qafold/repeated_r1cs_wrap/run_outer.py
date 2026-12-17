#!/usr/bin/env python3
"""Prove a private dense BVA stream and independently verify the outer proof.

Linux, GNU time. Set TMPDIR to private storage with space for the native
bundle. Only the three files in the new output directory are for publication.
Keep stdout local: timing and resource use may depend on private inputs.
"""
import argparse
import ctypes
import errno
import hashlib
from blake3 import blake3
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

BACKENDS = {v: f"parcomm-matrix-outer-v{v}" for v in (1, 2, 3, 4, 5, 6, 7)}
BACKEND = BACKENDS[1]
BATCH_LOGS = [14, 14, 16]
DOT_TERMS = 16
DOT_BATCH_LOG = 10
PROJECTION_PARAMS = [127, 128]
PAIRED_HASH_PARAMS = [2, 32]
V7_PARAMS = [39, 4]  # F65521 radix bits and KoalaBear product group size.
FRI_POLICY = dict(outer_pcs="masked-additive-fri-ghash128", fri_queries=232, fri_log_inverse_rate=1)
FIELDS = {
    "f65521-ext8": ("parcomm-qafold", "F65521/F65521^8"),
    "koalabear-ext4": ("parcomm-qafold-koalabear-8b", "KoalaBear/KoalaBear^4"),
}
OPERATIONS = (
    "blake3_compressions", "extension_products", "modular_sums",
    "hash_batches", "product_batches", "sum_batches",
    "logical_port_words", "physical_port_words",
)


class Failure(Exception):
    """Only these messages may be printed, never raw native diagnostics."""


def require(ok, message):
    if not ok:
        raise Failure(message)


def check_fri_policy(data):
    require(all(type(data.get(k)) is type(v) and data[k] == v for k, v in FRI_POLICY.items()),
            "missing or incompatible masked additive FRI receipt")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--bin", type=Path, required=True, help="model_zk executable")
    parser.add_argument("--outer-version", type=int, choices=BACKENDS, default=1,
                        help="require this outer prover and verifier version (default 1)")
    parser.add_argument("--native-dir", type=Path, required=True)
    parser.add_argument("--native-tree-cache-mib", type=int,
                        help="retain native Merkle levels between phases (MiB, v10 default 1024, "
                             "other versions default 0, 0 selects full tree recomputation)")
    parser.add_argument("--field", required=True, choices=FIELDS)
    parser.add_argument("--description", type=Path, required=True, help="private dense BVA stream JSON")
    parser.add_argument("--input", required=True, help="signed i8 or little-endian i16 BVA file, or - for stdin")
    parser.add_argument("--hidden-capacity", type=Path, required=True, help="public capacity JSON")
    parser.add_argument("--private-points", type=Path, help="private native points JSON, otherwise sampled")
    parser.add_argument("--output", required=True, type=Path, help="new public directory, must not exist")
    parser.add_argument("--threads", type=int, required=True, help="prover threads, verifier always uses one")
    parser.add_argument("--interleave-log", type=int, default=7)
    parser.add_argument("--packed-log", type=int, default=4)
    parser.add_argument("--chunk-log", type=int, default=30)
    parser.add_argument("--terminal-log", type=int,
                        help="default 10, derived from capacity when switches are pinned")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--merged-switches", type=int, choices=(0, 1, 2), default=0,
                      help="v5: jointly switch witness and generator claims once or twice. "
                      "0 preserves the original opening and Decide.")
    mode.add_argument("--optimize-inner", action="store_true",
                        help="v5 only: minimize private proof bytes before committing. "
                        "Use --interleave-log as a lower bound and --terminal-log as an upper bound. "
                        "Narrower interleaves require more memory for row hashes and setup.")
    parser.add_argument("--tree-cache-mib", type=int,
                        help="retained Merkle node budget in MiB (v5 default 16 unless set by environment, 0 disables)")
    args = parser.parse_args()
    if args.terminal_log is None and not args.merged_switches:
        args.terminal_log = 10
    return args


def plan_inner(args):
    require(args.outer_version == 5, "inner planning requires --outer-version 5")
    switches = getattr(args, "merged_switches", 0)
    require(not (switches and getattr(args, "optimize_inner", False)), "ambiguous switch policy")
    result = subprocess.run(
        [args.bin, "plan-merged" if switches else "plan-inner", args.field, args.hidden_capacity,
         str(args.packed_log), str(args.interleave_log), str(switches or args.terminal_log)],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    require(result.returncode == 0, "inner planning failed, check capacity and bounds")
    plans = [json.loads(result.stdout)] if switches else json.loads(result.stdout)
    require(isinstance(plans, list) and plans, "no inner candidate")
    best = plans[0]
    require(best["field"] == args.field and best["query_rf_bits"] == 100
            and best["logical_log"] == json.loads(args.hidden_capacity.read_bytes())["logical_log"]
            and best["packed_log"] == args.packed_log
            and args.interleave_log <= best["interleave_log"] <= 7
            and 1 <= best["terminal_log"] <= (21 if switches == 1 else 16)
            and (switches or best["terminal_log"] <= args.terminal_log)
            and best["native_proof_bytes"] == min(p["native_proof_bytes"] for p in plans),
            "inconsistent inner plan")
    if switches:
        lane_log = 3 if args.field == "f65521-ext8" else 2
        require(best["merged_switches"] == switches
                and best["interleave_log"] == args.interleave_log
                and len(best["opening_queries_and_rows"]) == switches + 1
                and best["terminal_log"] == best["logical_log"] - lane_log - (1 + switches) * args.interleave_log
                and args.terminal_log in (None, best["terminal_log"]),
                "merged terminal size does not match the public capacity and switch count")
    return best


def measure(work, phase, threads, command, stream=False, *, version=1):
    # Do not save command lines, stderr, stdout, or native metrics as public files.
    report = work / (phase + ".rss")
    result = subprocess.run(
        ["/usr/bin/time", "-f", "%x %M", "-o", report, *map(str, command)],
        env=dict(os.environ, RAYON_NUM_THREADS=str(threads), LC_ALL="C"),
        stdin=None if stream else subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    require(result.returncode == 0, f"{phase} failed with exit code {result.returncode}")
    status, rss = map(int, report.read_text().split())
    require(status == 0 and rss > 0, f"{phase} resource measurement failed")
    records = [json.loads(line) for line in result.stdout.splitlines() if line.strip().startswith(b"{")]
    require(records and records[-1]["verified"] is True, f"{phase} failed verification")
    if phase == "native":
        require([r["stage"] for r in records if "stage" in r] == ["committed", "zk_precommit", "zk_bind"],
                "native hidden commitment or binding missing")
    else:
        require(len(records) == 1 and records[0]["zk"] is True and records[0]["backend"] == BACKENDS[version]
                and records[0]["batch_logs"] == BATCH_LOGS,
                f"unexpected {phase} backend")
        if version >= 5:
            check_fri_policy(records[0])
    return records[-1], rss


def timing(data, rss, *keys):
    times = {k: data[k] for k in keys}
    require(all(type(t) in (int, float) and math.isfinite(t) and t >= 0 for t in times.values()),
            "invalid timing record")
    return dict(times, peak_rss_kib=rss, verified=True)


def native_prove(args, work, bundle):
    binary, field = FIELDS[args.field]
    # This cap is independent of the outer FRI tree cache and lives only in
    # the native prover. It is never part of the public statement or proof.
    cap_mib = getattr(args, "native_tree_cache_mib", None)
    if cap_mib is None:
        cap_mib = 1024 if getattr(args, "outer_version", None) == 10 else 0
    require(0 <= cap_mib < 1 << 44, "invalid native Merkle cache size")
    command = [
        args.native_dir.absolute() / binary, "prove",
        "--input", "-" if args.input == "-" else Path(args.input).absolute(),
        "--description", args.description.absolute(), "--output", bundle,
        "--threads", args.threads, "--chunk-log", args.chunk_log,
        "--interleave-log", args.interleave_log, "--packed-log", args.packed_log,
        "--terminal-log", args.terminal_log, "--cache-mode", "cached" if cap_mib else "recompute",
        "--hidden-capacity", args.hidden_capacity.absolute(), "--zk-precommit", args.bin,
    ]
    if cap_mib:
        command.extend(("--native-tree-cache-mib", cap_mib))
    if getattr(args, "merged_switches", 0):
        command.extend(("--merged-switches", args.merged_switches))
    if args.private_points:
        command.extend(("--private-points", args.private_points.absolute()))
    _, rss = measure(work, "native", args.threads, command, stream=args.input == "-")
    data = json.loads((bundle / "result.json").read_bytes())
    require(data["verified"] is True and data["field"] == field
            and data["prover_threads"] == args.threads and data["verifier_threads"] == 1
            and data["root_bytes"] == 32 and data["prover_profile"]["native_openings"] == 1
            and data["verifier_profile"]["authenticated_roots"] == 1
            and data["proof_bytes"] == (bundle / "proof.bin").stat().st_size > 0,
            "unexpected private opening or field")
    parts = ("commit_seconds", "zk_commit_seconds", "zk_bind_seconds", "opening_with_serialization_seconds")
    native = timing(data, rss, "setup_seconds", "input_seconds", "claim_generation_seconds",
                    "total_prover_seconds", *parts)
    require(math.isclose(native["total_prover_seconds"], sum(native[k] for k in parts)),
            "inconsistent native prover time")
    native["proof_bytes"] = data["proof_bytes"]
    if cap_mib:
        retained = data.get("native_tree_cached_bytes")
        require(data.get("cache_mode") == "cached" and type(retained) is int
                and data.get("native_tree_cache_limit_bytes") == cap_mib << 20
                and 0 < retained <= cap_mib << 20, "invalid native tree cache receipt")
        native.update(native_tree_cache_limit_bytes=cap_mib << 20, native_tree_cached_bytes=retained)
    if getattr(args, "merged_switches", 0):
        require(data["prover_profile"]["pcs_decide_seconds"] == 0,
                "unexpected standalone Decide in merged mode")
        native["merged_switches"] = args.merged_switches
    return native


def stage_statements(args, bundle, prior, claims):
    # Allow only the public capacity, configuration and salted commitments.
    first, second = [(bundle / path.name).read_bytes() for path in (prior, claims)]
    public, expected = json.loads(first), json.loads(second)
    config = dict(interleave_log=args.interleave_log, packed_log=args.packed_log, chunk_log=args.chunk_log,
                  terminal_log=args.terminal_log, query_rf_bits=100)
    if getattr(args, "merged_switches", 0):
        config["merged_switches"] = args.merged_switches
    require(set(public) == {"version", "field", "capacity", "config", "parameter_digest", "digest", "shape_digest"}
            and set(expected) == {"point_digest", "value_digest"}
            and public["field"] == args.field and public["version"] == 4 and public["config"] == config
            and public["capacity"] == json.loads(args.hidden_capacity.read_bytes())
            and set(public["capacity"]) == {"slots", "dimension_log", "logical_log", "max_entries"},
            "unexpected public statement")
    for digest in (public["digest"], public["shape_digest"], public["parameter_digest"], *expected.values()):
        require(isinstance(digest, str) and len(digest) == 64
                and all(c in "0123456789abcdef" for c in digest), "invalid commitment digest")
    for path, encoded, record in ((prior, first, public), (claims, second, expected)):
        require(json.dumps(record, separators=(",", ":")).encode() == encoded, "noncanonical public statement")
        path.write_bytes(encoded)
    return first, second


def proof_hash(path):
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def check_frame(proof, statements, version):
    # Bind the requested version even when no row happens to use a dot block.
    magic = f"PCB3V{version:03}".encode()
    domain = f"ParComm/M4/collection-v4/outer-matrix/v{version}".encode()
    params = bytes(BATCH_LOGS + ([DOT_TERMS, DOT_BATCH_LOG] if version >= 3 else [])
                   + (PROJECTION_PARAMS if version >= 5 else [])
                   + (PAIRED_HASH_PARAMS if version >= 6 else [])
                   + (V7_PARAMS if version == 7 else []))
    digest = blake3(domain + magic + params + b"[" + b",".join(statements) + b"]").digest()
    with proof.open("rb") as stream:
        header = stream.read(48)
    # Projected versions carry the masked projection y before the proof proper.
    prefix = 16 if version >= 5 else 0
    require(header[:8] == magic and header[8:40] == digest
            and int.from_bytes(header[40:48], "little") == proof.stat().st_size - 48 > prefix,
            "invalid outer proof frame or statement binding")


def check_projected_ports(data, field, version=5):
    degree = {"f65521-ext8": 8, "koalabear-ext4": 4}[field]
    # Each M4 pair spans two physical rows. From v6 each physical hash
    # row packs two compressions, so pad hash columns to four calls.
    words = 4 + 2 * PROJECTION_PARAMS[1]
    for op, width in (("blake3_compressions", 35), ("extension_products", 3 * degree),
                      ("modular_sums", 3), ("dot_blocks", (2 * DOT_TERMS + 1) * degree)):
        count = data[op]
        alignment = 2 * PAIRED_HASH_PARAMS[0] if version >= 6 and op == "blake3_compressions" else 2
        words += ((count + alignment - 1) // alignment) * alignment * width
    require(data["logical_port_words"] == words, "invalid projected routing statistics")


def prove_and_verify(args, work, public):
    version = args.outer_version
    planned = getattr(args, "optimize_inner", False) or getattr(args, "merged_switches", 0)
    plan = plan_inner(args) if planned else None
    if plan:
        args = argparse.Namespace(**{**vars(args), "interleave_log": plan["interleave_log"],
                                     "terminal_log": plan["terminal_log"]})
    backend = BACKENDS[version]
    prior, claims, proof = [public / name for name in ("zk-commitment.json", "zk-claims.json", "proof.bin")]
    with tempfile.TemporaryDirectory(prefix="parcomm-private-") as tmp:
        bundle = Path(tmp).absolute() / "native"
        native = native_prove(args, work, bundle)
        if plan:
            require(native["proof_bytes"] == plan["native_proof_bytes"],
                    "native proof size differs from public plan")
            native["plan"] = plan
        statements = stage_statements(args, bundle, prior, claims)
        data, rss = measure(work, "wrapper", args.threads, [
            args.bin, "wrap-outer", bundle, prior, claims, proof,
        ], version=version)
        require(proof.is_file() and not proof.is_symlink() and proof.stat().st_size == data["proof_bytes"] > 0,
                "invalid outer proof output")
        check_frame(proof, statements, version)
        outer = timing(data, rss, "input_seconds", "circuit_setup_seconds", "zk_setup_seconds",
                       "witness_seconds", "zk_prover_seconds", "wrapper_prover_seconds",
                       "in_process_verifier_seconds")
        outer.update(backend=backend, zk=True, proof_bytes=data["proof_bytes"],
                     batch_logs=BATCH_LOGS, control_shards=data["control_shards"])
        for key in OPERATIONS:
            require(type(data[key]) is int and data[key] >= 0, "invalid outer operation count")
            outer[key] = data[key]
        for op, batches, log in zip(OPERATIONS[:3], OPERATIONS[3:6], BATCH_LOGS):
            limit = 1 << log
            if version >= 6 and op == "blake3_compressions":
                limit *= PAIRED_HASH_PARAMS[0]
            require(outer[op] > 0 and outer[batches] == (outer[op] + limit - 1) // limit,
                    "inconsistent outer batch count")
        if version >= 3:
            blocks, batches = data["dot_blocks"], data["dot_batches"]
            limit = 1 << DOT_BATCH_LOG
            require(type(blocks) is int and blocks >= 0 and type(batches) is int
                    and batches == (blocks + limit - 1) // limit, "inconsistent dot batch count")
            outer.update(dot_blocks=blocks, dot_batches=batches)
            if version >= 5:
                check_projected_ports(outer, args.field, version)
                outer.update(FRI_POLICY)
        else:
            require(data.get("dot_blocks", 0) == data.get("dot_batches", 0) == 0,
                    "unexpected dot operations")
        require(outer["control_shards"] > 0 and 0 < outer["physical_port_words"] <= outer["logical_port_words"],
                "invalid outer routing statistics")
        # This schedule is derived from the public capacity and configuration.
        rounds = data["opening_queries_and_rows"]
        require(rounds and data["decide_levels"] == len(rounds) - 1
                and all(type(n) is int and type(rows) is int and 0 <= n <= rows for n, rows in rounds),
                "invalid opening schedule")
        outer.update(opening_queries_and_rows=rounds, decide_levels=data["decide_levels"])
        if plan:
            require(rounds == plan["opening_queries_and_rows"], "opening schedule differs from plan")
        require((prior.read_bytes(), claims.read_bytes()) == statements, "wrapper changed statement")
        digest = proof_hash(proof)

    # The independent verifier cannot use any of the private bundle.
    data, rss = measure(work, "verifier", 1, [args.bin, "verify-outer", prior, claims, proof],
                        version=version)
    require(data["proof_bytes"] == outer["proof_bytes"] and proof_hash(proof) == digest
            and (prior.read_bytes(), claims.read_bytes()) == statements
            and set(public.iterdir()) == {prior, claims, proof}
            and all(p.is_file() and not p.is_symlink() for p in (prior, claims, proof)),
            "unexpected public output or modified proof")
    verify = timing(data, rss, "input_seconds", "circuit_setup_seconds", "zk_setup_seconds",
                    "zk_verifier_seconds", "independent_verifier_seconds", "verifier_including_compilation_seconds")
    verify.update(backend=backend, zk=True, proof_bytes=data["proof_bytes"])
    if version >= 5:
        verify.update(FRI_POLICY)
    return dict(
        backend=backend, field=args.field, zk=True, verified=True, prover_threads=args.threads, verifier_threads=1,
        native=native, wrapper=outer, verifier=verify,
        proof_bytes=outer["proof_bytes"], proof_sha256=digest,
        total_prover_seconds=native["total_prover_seconds"] + outer["wrapper_prover_seconds"],
        independent_verifier_seconds=verify["independent_verifier_seconds"],
        prover_setup_seconds=native["setup_seconds"] + outer["circuit_setup_seconds"] + outer["zk_setup_seconds"],
        verifier_setup_seconds=verify["circuit_setup_seconds"] + verify["zk_setup_seconds"],
        peak_rss_kib=max(native["peak_rss_kib"], outer["peak_rss_kib"]),
    )


def publish(public, output):
    # Linux RENAME_NOREPLACE publishes all files in one operation. In
    # particular it refuses a competing process's empty output directory.
    rename = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    if rename is not None:
        if rename(-100, os.fsencode(public), -100, os.fsencode(output), 1) == 0:
            return
        require(ctypes.get_errno() in (errno.EINVAL, errno.ENOSYS, errno.ENOTSUP),
                "cannot publish output without replacing an existing path")
    # WSL Windows mounts can reject RENAME_NOREPLACE. Reserve a new
    # directory exclusively, populate it without overwrites, proof last.
    output.mkdir(mode=0o700)
    created = []
    try:
        for name in ("zk-commitment.json", "zk-claims.json", "proof.bin"):
            os.link(public / name, output / name)
            created.append(output / name)
    except BaseException:
        for path in created:
            path.unlink()
        output.rmdir()
        raise


def main():
    args = arguments()
    os.umask(0o077)
    args.bin = args.bin.absolute()
    require(args.threads > 0, "--threads must be positive")
    if args.tree_cache_mib is not None:
        require(0 <= args.tree_cache_mib < 1 << 44, "invalid Merkle cache size")
        os.environ["PARCOMM_OUTER_TREE_CACHE_BYTES"] = str(args.tree_cache_mib << 20)
    elif args.outer_version == 5:
        os.environ.setdefault("PARCOMM_OUTER_TREE_CACHE_BYTES", str(16 << 20))
    output = args.output.absolute()
    require(not os.path.lexists(output), "output already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".parcomm-outer-", dir=output.parent) as tmp:
        work = Path(tmp)
        public = work / "public"
        public.mkdir(mode=0o700)
        result = prove_and_verify(args, work, public)
        summary = json.dumps(result, allow_nan=False, separators=(",", ":"))
        publish(public, output)
    print(summary)


if __name__ == "__main__":
    try:
        main()
    except Failure as error:
        sys.exit(f"run_outer: {error}")
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        sys.exit("run_outer: input, process output, or filesystem error")
