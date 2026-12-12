#!/usr/bin/env python3
"""Compare outer protocols on the same small synthetic private v4 opening.

Linux with GNU time. Generate one private bundle per field and release it
before independent verification. Each wrapper runs once. Keep summary.json
local. The per-variant directories contain only public verification inputs.
The 128-column fixture exercises the row dot product even at full disclosure
of the codeword to the *private* native verifier.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

from projection_workload import check_variants
from run_collection_wrap import CASES, SAMPLED_SHAPES, sample_matrices, save
from run_outer import (BATCH_LOGS, FRI_POLICY, check_frame, check_fri_policy, check_projected_ports, native_prove,
                       proof_hash, require, stage_statements, timing)
from test_outer import PUBLIC, negative_cases, private_points

VERSIONS = {"baseline": 1, "folded": 2, "dots": 3, "shared": 4, "projected": 5,
            "paired": 6, "cached": 6, "grouped": 7}


def fixture(args, field, scratch, bundle, *, terminal_log=7):
    width = CASES[field][2]
    _, stream = sample_matrices(width, SAMPLED_SHAPES)
    config = argparse.Namespace(
        field=field, bin=args.baseline, native_dir=args.native_dir, threads=args.threads,
        interleave_log=7, packed_log=4, chunk_log=args.logical_log, terminal_log=terminal_log,
        description=scratch / "description.json", input=scratch / "input.bin",
        hidden_capacity=scratch / "capacity.json", private_points=scratch / "points.json",
    )
    entries = len(stream) // width
    config.input.write_bytes(stream)
    save(config.description, dict(format="parcomm-dense-bva-stream-description",
                                 storage_dtype=f"i{width * 8}", shapes=SAMPLED_SHAPES,
                                 stream_bytes=len(stream),
                                 layout=dict(logical_entries=1 << (entries - 1).bit_length())))
    # The v4 public bound requires ceil(256 * max_entries / 225)
    # rounded to the next power of two to give exactly 2^logical_log.
    save(config.hidden_capacity, dict(slots=args.slots, dimension_log=args.dimension_log,
                                      logical_log=args.logical_log,
                                      max_entries=225 << (args.logical_log - 8)))
    save(config.private_points, private_points(width, SAMPLED_SHAPES))
    return config, native_prove(config, scratch, bundle)


def run(scratch, version, exe, threads, action, *files, cache_bytes=0):
    resources = scratch / f"{action}-{version}.rss"
    p = subprocess.run(["/usr/bin/time", "-f", "%x %M", "-o", resources, exe, action, *files],
                       cwd=scratch, env=dict(os.environ, RAYON_NUM_THREADS=str(threads), LC_ALL="C",
                                             PARCOMM_OUTER_TREE_CACHE_BYTES=str(cache_bytes),
                                             PARCOMM_OUTER_TREE_PROFILE="1",
                                             PARCOMM_OUTER_CHIP_PROFILE="1"),
                       stdin=subprocess.DEVNULL, capture_output=True)
    require(p.returncode == 0, f"v{version} {action} failed with exit code {p.returncode}")
    status, rss = map(int, resources.read_text().split())
    data = json.loads(p.stdout)
    require(status == 0 and rss > 0 and data["verified"] is True and data["zk"] is True
            and data["backend"] == f"parcomm-matrix-outer-v{version}" and data["batch_logs"] == BATCH_LOGS,
            "inconsistent variant or verification receipt")
    if version >= 5:
        check_fri_policy(data)
    base = ("input_seconds", "circuit_setup_seconds", "zk_setup_seconds")
    if action == "verify-outer":
        result = timing(data, rss, *base, "zk_verifier_seconds", "independent_verifier_seconds")
        require(math.isclose(result["independent_verifier_seconds"],
                             result["input_seconds"] + result["zk_verifier_seconds"]),
                "verifier time mismatch")
    else:
        result = timing(data, rss, *base, "witness_seconds", "zk_prover_seconds",
                        "wrapper_prover_seconds", "in_process_verifier_seconds")
        require(math.isclose(result["wrapper_prover_seconds"],
                             result["witness_seconds"] + result["zk_prover_seconds"]),
                "wrapper time mismatch")
        for key in ("masked_m4_and_links_s", "spartan_and_joint_pcs_s"):
            hits = re.findall(rb"^" + key.encode() + rb"=([0-9]+\.[0-9]+)$", p.stderr, re.M)
            require(len(hits) == 1, f"missing stage {key}")
            result[key] = float(hits[0])
        # Deferred witness generation is already in the M4 span.
        result["remaining_seconds"] = (result["wrapper_prover_seconds"]
                                       - result["masked_m4_and_links_s"]
                                       - result["spartan_and_joint_pcs_s"])
        require(result["remaining_seconds"] >= 0, "overlapping phase accounting")
        if version >= 6 or b"merkle_build_s=" in p.stderr:
            for key in ("merkle_build_s", "merkle_rebuild_s", "merkle_node_bytes",
                        "merkle_cached_bytes", "merkle_rebuilt_bytes", "merkle_cache_limit_bytes"):
                hits = re.findall(rb"\b" + key.encode() + rb"=([0-9.]+)", p.stderr)
                require(len(hits) == 1, f"expected one {key} statistic")
                result[key] = (float if key.endswith("_s") else int)(hits[0])
            require(result["merkle_cache_limit_bytes"] == cache_bytes
                    and result["merkle_cached_bytes"] <= cache_bytes, "tree cache budget exceeded")
            cap = re.findall(rb"\bmerkle_cap_bytes=([0-9]+)", p.stderr)
            if cap:
                require(len(cap) == 1 and int(cap[0]) <= result["merkle_cached_bytes"], "invalid Merkle cap")
                result["merkle_cap_bytes"] = int(cap[0])
        for key in ("blake2s_compressions", "extension_products", "modular_sums", "hash_batches",
                    "product_batches", "sum_batches", "control_shards", "physical_port_words",
                    "logical_port_words", "opening_queries_and_rows", "batch_logs"):
            result[key] = data[key]
        if version >= 3:
            for key in ("dot_blocks", "dot_batches"):
                require(data[key] > 0, "fixture missed the dot template")
                result[key] = data[key]
        # Read fixed geometry only. Do not copy the private diagnostics.
        counts = [int(x) for x in re.findall(rb"^chip=\d+ .*? trace_elements=(\d+)$", p.stderr, re.M)]
        stages = re.findall(rb"^m4_chip=(\d+) populate_and_prove_s=([0-9.]+)$", p.stderr, re.M)
        if stages or version >= 7:
            require([int(index) for index, _ in stages] == list(range(len(counts))),
                    "out-of-order chip timings")
            links = re.findall(rb"^m4_links_s=([0-9.]+)$", p.stderr, re.M)
            require(len(links) == 1, "missing wiring time")
            result["m4_links_s"] = float(links[0])
            result["populate_and_prove_s"] = {}
        result["traces"] = {}
        cursor = 0
        for key in ("control_shards", "hash_batches", "product_batches", "sum_batches", "dot_batches"):
            n = result.get(key, 0)
            elems = counts[cursor:cursor + n]
            require(len(elems) == n and all(elems), "missing trace statistics")
            result["traces"][key] = dict(elements=sum(elems),
                                         padded=sum(1 << (x - 1).bit_length() for x in elems))
            if stages:
                result["populate_and_prove_s"][key] = sum(float(t) for _, t in stages[cursor:cursor + n])
            cursor += n
        require(cursor == len(counts), "unexpected extra trace")
        for key in ("outer_mul", "retained_basefold_bytes"):
            hits = re.findall(rb"\b" + key.encode() + rb"=(\d+)", p.stderr)
            require(len(hits) == 1, f"missing {key}")
            result[key] = int(hits[0])
    result.update(backend=data["backend"], proof_bytes=data["proof_bytes"], zk=True,
                  setup_seconds=result["circuit_setup_seconds"] + result["zk_setup_seconds"])
    if version >= 5:
        result.update(FRI_POLICY)
    return result


def compare(args, field):
    parent = args.out / field
    parent.mkdir()
    variants = {}
    with tempfile.TemporaryDirectory(prefix="variant-native-") as tmp:
        scratch = Path(tmp)
        bundle = scratch / "native"
        config, native = fixture(args, field, scratch, bundle)
        original = tuple((bundle / name).read_bytes() for name in PUBLIC[:2])
        for key, version in args.versions.items():
            print(field, key, "wrap", flush=True)
            directory = parent / key
            directory.mkdir()
            prior, expected, proof = [directory / name for name in PUBLIC]
            require(stage_statements(config, bundle, prior, expected) == original, "statement changed")
            wrapper = run(scratch, version, getattr(args, key), args.threads, "wrap-outer",
                          bundle, prior, expected, proof,
                          cache_bytes=(args.tree_cache_mib << 20) if key == "cached" else 0)
            check_frame(proof, original, version)
            require(proof.stat().st_size == wrapper["proof_bytes"], "invalid outer frame")
            if version >= 5:
                check_projected_ports(wrapper, field, version)
            variants[key] = dict(wrapper=wrapper, proof_sha256=proof_hash(proof))
    # Independent verification starts only after removing the private directory.
    with tempfile.TemporaryDirectory(prefix="variant-verify-") as tmp:
        scratch = Path(tmp)
        for key, version in args.versions.items():
            record = variants[key]
            print(field, key, "verify", flush=True)
            directory = parent / key
            files = [directory / name for name in PUBLIC]
            require(set(directory.iterdir()) == set(files)
                    and all(p.is_file() and not p.is_symlink() for p in files)
                    and tuple(p.read_bytes() for p in files[:2]) == original,
                    "unexpected public statement")
            exe = getattr(args, key)
            verifier = run(scratch, version, exe, 1, "verify-outer", *files)
            require(verifier["proof_bytes"] == record["wrapper"]["proof_bytes"]
                    and proof_hash(files[-1]) == record["proof_sha256"], "proof mismatch")
            record["verifier"] = verifier
            cases = ("bit_flip", "projection_flip") if version >= 5 else ("bit_flip",)
            if version == 7:
                cases = None  # Exercise all commitment, body and projection mutations.
            record["rejected"] = negative_cases(exe, directory, scratch, cases=cases, version=version)
            for other in args.versions:
                if args.versions[other] == version:
                    continue
                p = subprocess.run([getattr(args, other), "verify-outer", *files], cwd=scratch,
                                   env=dict(os.environ, RAYON_NUM_THREADS="1"),
                                   stdin=subprocess.DEVNULL, capture_output=True)
                require(p.returncode == 1 and b"invalid outer proof format" in p.stderr
                        and b"panicked" not in p.stderr, "wrong-version proof not cleanly rejected")
                record["rejected"].append(f"wrong_verifier_{other}")
            record["verified"] = True
    base = variants["baseline"]["wrapper"]
    for key, variant in variants.items():
        actual = variant["wrapper"]
        for counter in ("blake2s_compressions", "opening_queries_and_rows"):
            require(base[counter] == actual[counter], "changed native verification workload")
        if key == "folded":
            for counter in ("extension_products", "modular_sums"):
                require(base[counter] == actual[counter], "changed folded operation count")
        if args.versions[key] >= 3:
            require(actual["dot_batches"] == (actual["dot_blocks"] + 1023) // 1024,
                    "inconsistent dot batch count")
    estimates = check_variants(variants, args.slots, args.dimension_log, args.logical_log,
                               {"f65521-ext8": 8, "koalabear-ext4": 4}[field])
    for key, version in args.versions.items():
        if version < 5:
            continue
        projected = variants[key]["wrapper"]
        hashes = projected["blake2s_compressions"]
        batch = 1 << (BATCH_LOGS[0] + int(version >= 6))
        require(projected["hash_batches"] == (hashes + batch - 1) // batch,
                "inconsistent hash batches")
        for op, expected in (("dot_blocks", "dot_blocks"),
                             ("extension_products", "v4_single_products"),
                             ("modular_sums", "v4_modular_sums")):
            require(projected[op] == estimates[expected], f"changed v{version} {op}")
        if "shared" in variants:
            shared = variants["shared"]["wrapper"]
            extra = 70 if version >= 6 and hashes % 4 in (1, 2) else 0
            require(projected["logical_port_words"] == shared["logical_port_words"] + 256 + extra,
                    "unexpected logical port delta for projected wiring")
    if "paired" in variants and "cached" in variants:
        # Random challenges can change multiproof length, but not circuit geometry.
        for metric in ("traces", "logical_port_words", "physical_port_words", "merkle_node_bytes"):
            require(variants["paired"]["wrapper"][metric] == variants["cached"]["wrapper"][metric],
                    f"cache changed {metric}")
    return dict(field=field, native=native, variants=variants)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (*VERSIONS, "native-dir", "out"):
        parser.add_argument("--" + key, required=key not in VERSIONS or key == "baseline", type=Path)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--logical-log", type=int, choices=range(14, 19), default=14)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--tree-cache-mib", type=int, default=512, help="node budget for --cached only")
    parser.add_argument("--slots", type=int, default=2, choices=(2, 4, 8, 16, 32, 64))
    parser.add_argument("--dimension-log", type=int, choices=range(7, 19))
    args = parser.parse_args()
    require(args.threads > 0, "expected a positive thread count")
    require(0 < args.tree_cache_mib < (1 << 44), "expected a positive tree cache size")
    os.umask(0o077)
    fields = [args.case] if args.case else list(CASES)
    args.dimension_log = args.dimension_log or max(7, args.logical_log // 2)
    require(args.slots << (2 * args.dimension_log) >= 225 << (args.logical_log - 8),
            "slot and dimension bounds too small")
    args.versions = {k: v for k, v in VERSIONS.items() if getattr(args, k)}
    require(len(args.versions) >= 2, "supply at least one outer candidate")
    for key in args.versions:
        setattr(args, key, getattr(args, key).resolve(strict=True))
    if args.cached and args.paired:
        require(proof_hash(args.paired) == proof_hash(args.cached), "cache comparison requires one binary")
    args.native_dir = args.native_dir.resolve(strict=True)
    args.out = args.out.absolute()
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(scope="synthetic hidden v4 shared input, one wrap per variant",
                  prover_threads=args.threads, verifier_threads=1, logical_log=args.logical_log,
                  slots=args.slots, dimension_log=args.dimension_log,
                  binary_sha256={k: proof_hash(getattr(args, k)) for k in args.versions}, cases=[])
    for field in fields:
        report["cases"].append(compare(args, field))
        save(args.out / "summary.json", report)
        print(field, "verified", flush=True)


if __name__ == "__main__":
    main()
