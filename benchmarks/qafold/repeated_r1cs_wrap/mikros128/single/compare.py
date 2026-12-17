#!/usr/bin/env python3
"""Run one private QAFold opening through a matched set of outer protocols, one trial each."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import shutil
import subprocess
import sys
import tempfile

from blake3 import blake3

REL = Path("benchmarks/qafold/repeated_r1cs_wrap")
MAGIC = b"PCB3V010"
DOMAIN = b"ParComm/Binary/collection-v4/single-packed/v10"
BACKEND = "parcomm-single-packed-v10"
PARAMETERS = bytes([2, 64, 16, 39, 4])


def digest(statements, *, domain=DOMAIN, magic=MAGIC, parameters=PARAMETERS):
    return blake3(domain + magic + parameters + b"[" + b",".join(statements) + b"]").digest()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def run(runner, work, version, exe, folder, threads, bundle=None):
    proving = bundle is not None
    phase = "wrap-outer" if proving else "verify-outer"
    statement = [folder / "zk-commitment.json", folder / "zk-claims.json"]
    proof = folder / "proof.bin"
    stats = work / (phase + ".rss")
    cmd = [exe, phase, *([bundle] if proving else []), *statement, proof]
    proc = subprocess.run(["/usr/bin/time", "-f", "%x %M", "-o", stats, *cmd], capture_output=True,
                          stdin=subprocess.DEVNULL, env=dict(os.environ, RAYON_NUM_THREADS=str(threads)))
    # Only numeric diagnostics go into the public benchmark report.
    profile = {}
    for key, value in re.findall(rb"(?:^| )([a-z_0-9]+)=([0-9]+(?:\.[0-9]+)?)(?=$| )",
                                 proc.stderr, flags=re.MULTILINE):
        if key.startswith((b"single_", b"native_", b"spartan_", b"outer_mul", b"m4_links",
                           b"masked_m4_", b"retained_basefold", b"merkle_", b"stream_mask",
                           b"direct_masked_fri")):
            profile[key.decode()] = float(value) if b"." in value else int(value)
    if proc.returncode:
        print(phase, proc.returncode, profile, file=sys.stderr)
        # This is a local synthetic fixture, never a production input or private model run.
        raise RuntimeError(proc.stderr.decode(errors="replace")[-1000:])
    status, peak = map(int, stats.read_text().split())
    data = json.loads(proc.stdout)
    check(status == 0 and peak > 0 and data["verified"] is True and data["zk"] is True,
          f"{phase} failed")
    check(data["proof_bytes"] == proof.stat().st_size > 48, "proof size")
    runner.check_fri_policy(data)
    check(data["backend"] == (BACKEND if version == 10 else runner.BACKENDS[version]), "wrong protocol")
    check(data["batch_logs"] == (runner.BATCH_LOGS if version == 7 else [0, 0, 0]), "wrong batches")
    if proving and version in (10, 11, 12, 13, 14, 15, 16):
        check(data["control_shards"] == 1 and data["physical_port_words"] == 0, "detached traces")
        check(profile["native_oracles"] == 5 and profile["native_rounds"] == 3
              and profile["outer_mul"] > 0 and profile["single_imul"] > 0 and
              b"m4_chip=" not in proc.stderr, "wrong masked oracle schedule")
    data.update(peak_rss_kib=peak, profile=profile, threads=threads)
    return data


def negatives(exe, other, folder, *, runner=None, version=11):
    rejected = []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        prior, claims, proof = [path / x for x in ("zk-commitment.json", "zk-claims.json", "proof.bin")]
        for file in (prior, claims, proof):
            shutil.copyfile(folder / file.name, file)
        raw = proof.read_bytes()
        for label in ("wrong_protocol", "corruption", "value_digest", "shape_digest", "point_digest"):
            for path_out in (prior, claims):
                shutil.copyfile(folder / path_out.name, path_out)
            if label == "corruption":
                proof.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
            elif label.endswith("_digest"):
                target = prior if label == "shape_digest" else claims
                obj = json.loads(target.read_bytes())
                old = obj[label]
                obj[label] = f"{int(old[0], 16) ^ 1:x}" + old[1:]
                target.write_bytes(json.dumps(obj, separators=(",", ":")).encode())
                # Recompute the outer digest to test transcript binding beyond frame validation.
                statements = (prior.read_bytes(), claims.read_bytes())
                if runner is None:
                    proof.write_bytes(MAGIC + digest(statements) + raw[40:])
                else:
                    magic = f"PCB3V{version:03}".encode()
                    domain = f"ParComm/Binary/collection-v4/single-packed/v{version}".encode()
                    arithmetic = getattr(runner, f"V{version}_PARAMS")
                    binding = digest(statements, domain=domain, magic=magic,
                                     parameters=bytes([2, 64, runner.DOT_TERMS, *arithmetic]))
                    proof.write_bytes(magic + binding + raw[40:])
                    runner.check_frame(proof, statements, version)
            p = subprocess.run([other if label == "wrong_protocol" else exe, "verify-outer",
                                prior, claims, proof], capture_output=True, stdin=subprocess.DEVNULL)
            check(p.returncode == 1 and b"Error:" in p.stderr and b"panicked" not in p.stderr,
                  f"bad rejection for {label}")
            rejected.append(label)
    return rejected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["tree", "native", "first", "second", "output"]:
        parser.add_argument(name, type=Path)
    pair = parser.add_mutually_exclusive_group()
    pair.add_argument("--v10-v11", action="store_true", help="use binaries v10 and v11 instead of v7 and v10")
    pair.add_argument("--v14-v16", type=Path, metavar="V15_BINARY",
                      help="compare v14, v15 with and without streamed masks, and v16")
    pair.add_argument("--v11-v14", action="store_true", help="compare v11 to v14 with offset suffixes")
    pair.add_argument("--v11-v13", action="store_true", help="compare v11 to v13 with shared range checks")
    pair.add_argument("--v11-v12", action="store_true", help="compare v11 to v12 with shared query prefixes")
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--dots", action="store_true", help="logical log 17 with sixteen-column interleaving")
    size.add_argument("--sampled", action="store_true", help="use the larger v7-v9 comparison fixture")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit-gib", type=int, default=24)
    parser.add_argument("--smoke", action="store_true", help="second binary only, first field")
    args = parser.parse_args()
    os.umask(0o077)
    sys.path.insert(0, str(args.tree.resolve() / REL))
    import run_outer as runner
    from run_collection_wrap import CASES, SAMPLED_SHAPES, SHAPES, sample_matrices, save
    from test_outer import private_points

    if args.limit_gib:
        _, hard = resource.getrlimit(resource.RLIMIT_AS)
        resource.setrlimit(resource.RLIMIT_AS, (args.limit_gib << 30, hard))
    for key in list(os.environ):
        if key.startswith("PARCOMM_"):
            del os.environ[key]
    os.environ.update(PARCOMM_OUTER_TREE_CACHE_BYTES=str(256 << 20), PARCOMM_M4_LEVEL="4",
                      PARCOMM_OUTER_CHIP_PROFILE="1", RAYON_NUM_THREADS="1")
    first, second = next((versions for enabled, versions in [
        (args.v14_v16, (14, 16)),
        (args.v11_v14, (11, 14)), (args.v11_v13, (11, 13)),
        (args.v11_v12, (11, 12)), (args.v10_v11, (10, 11)),
    ] if enabled), (7, 10))
    direct = first >= 10
    bins = {first: args.first.resolve(strict=True), second: args.second.resolve(strict=True)}
    if args.v14_v16:
        bins[15] = args.v14_v16.resolve(strict=True)
        check(len(set(bins.values())) == 3, "expected distinct binaries")
        os.environ["PARCOMM_OUTER_TREE_PROFILE"] = "1"
    if direct:
        check(all(runner.BACKENDS.get(k) == f"parcomm-single-packed-v{k}" for k in bins),
              f"expected a v{second}-capable runner")
        check(bins[first] != bins[second], "expected distinct binaries")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    save(out/"binaries.json", {str(k): hashlib.sha256(v.read_bytes()).hexdigest() for k, v in bins.items()})
    if args.dots or args.sampled:
        logical_log, interleave = (17, 4) if args.dots else (14, 3)
        # The v4 entry bound must round up to 2^logical_log after BVA expansion.
        capacity = dict(slots=8, dimension_log=9, logical_log=logical_log,
                        max_entries=225 << (logical_log - 8))
        shapes = SAMPLED_SHAPES
    else:
        capacity = dict(slots=2, dimension_log=5, logical_log=10, max_entries=900)
        shapes, interleave = SHAPES, 2
    log = capacity["logical_log"]
    for field in runner.FIELDS:
        records = {}
        with tempfile.TemporaryDirectory(prefix="private-opening-") as temp:
            work = Path(temp)
            width = CASES[field][2]
            _, stream = sample_matrices(width, shapes)
            save(work/"description.json", dict(format="parcomm-dense-bva-stream-description",
                 storage_dtype=f"i{width*8}", shapes=shapes, stream_bytes=len(stream),
                 layout=dict(logical_entries=1 << (len(stream)//width-1).bit_length())))
            save(work/"capacity.json", capacity)
            save(work/"points.json", private_points(width, shapes))
            (work/"input.bin").write_bytes(stream)
            opts = argparse.Namespace(chunk_log=log, interleave_log=interleave, packed_log=4,
                terminal_log=log-(3 if width == 1 else 2)-3*interleave, merged_switches=2,
                threads=args.threads, field=field, bin=bins[first], native_dir=args.native.resolve(),
                description=work/"description.json", input=str(work/"input.bin"),
                hidden_capacity=work/"capacity.json", private_points=work/"points.json", outer_version=first)
            bundle = work/"shared"
            native = runner.native_prove(opts, work, bundle)
            original = None
            order = [(first, ""), (second, "")]
            if args.v14_v16:
                order[1:1] = [(15, ""), (15, "-stream")]
            if direct and width == 2:
                order.reverse()
            for version, suffix in ([(second, "")] if args.smoke else order):
                if args.v14_v16:
                    stream_mask = version == 16 or suffix == "-stream"
                    os.environ["PARCOMM_STREAM_MASK"] = str(int(stream_mask))
                label = f"{field}-v{version}{suffix}"
                print("Proving", label, flush=True)
                public = out/label
                public.mkdir()
                files = [public/"zk-commitment.json", public/"zk-claims.json"]
                statements = runner.stage_statements(opts, bundle, *files)
                wrap = run(runner, work, version, bins[version], public, args.threads, bundle)
                check(tuple(f.read_bytes() for f in files) == statements, "statement changed")
                sig = [statements, wrap["opening_queries_and_rows"], wrap["blake3_compressions"]]
                if args.v14_v16:
                    prof = wrap["profile"]
                    check(prof.get("stream_mask", 0) == int(stream_mask), "mask path mismatch")
                    check(prof["merkle_cache_limit_bytes"] == 256 << 20, "unexpected tree cache")
                    sig.extend((wrap["modular_sums"], wrap["logical_port_words"]))
                if args.v11_v14:
                    # Only extension products in the two private offset monomials change.
                    n = (log + 3) // 4
                    span = ((capacity["slots"].bit_length() - 1) + 9) // 4
                    saved = (32 * capacity["slots"] * (n - 1 - span) - 4 * (log - 4 * span - 1)
                             if n > span + 1 else 0)
                    delta = saved if version == 14 else 0
                    sig.extend((wrap["extension_products"] + delta, wrap["dot_blocks"],
                                wrap["modular_sums"], wrap["logical_port_words"] + 3 * (8 // width) * delta))
                elif args.v11_v12:
                    # Each v12 slot adds one main dot and one padding dot. Normalize
                    # only those dots when comparing the native opening workload.
                    added = 2 * capacity["slots"] if version == 12 else 0
                    check(wrap["dot_blocks"] >= added, "missing hidden query dots")
                    sig.append(wrap["dot_blocks"] - added)
                    degree = 8 if width == 1 else 4
                    ports = (4 + 35 * wrap["blake3_compressions"] + 3 * degree * wrap["extension_products"]
                             + 3 * wrap["modular_sums"] + (2 * runner.DOT_TERMS + 1) * degree * wrap["dot_blocks"])
                    check(wrap["logical_port_words"] == ports, "wrong direct port count")
                else:
                    sig.extend((wrap["extension_products"], wrap["dot_blocks"]))
                if args.dots:
                    check(wrap["dot_blocks"] > 0, "expected a real dot block")
                if direct:
                    check(native["merged_switches"] == wrap["decide_levels"] ==
                          len(wrap["opening_queries_and_rows"]) - 1 == 2, "wrong switching schedule")
                    check(all(wrap[k] == 1 for k in ("hash_batches", "product_batches", "sum_batches"))
                          and wrap["dot_batches"] == int(wrap["dot_blocks"] > 0), "wrong batch counts")
                    if args.v10_v11 or args.v11_v13:
                        sig.extend((wrap["modular_sums"], wrap["logical_port_words"]))
                check(original is None or original == sig, "different workloads")
                original = sig
                proof = public/"proof.bin"
                if version == 7 or direct:
                    runner.check_frame(proof, statements, version)
                else:
                    head = proof.read_bytes()[:48]
                    check(head == MAGIC + digest(statements) + (wrap["proof_bytes"]-48).to_bytes(8, "little"),
                          "bad frame")
                check(stream[:64] not in proof.read_bytes(), "raw fixture in proof")
                records[version, suffix] = dict(field=field, shared_native=native, wrapper=wrap,
                    sha256=runner.proof_hash(proof), tree_cache_mib=256, capacity=capacity)
        # No private files remain. Independently read and verify each public proof.
        for (version, suffix), record in records.items():
            label = f"{field}-v{version}{suffix}"
            with tempfile.TemporaryDirectory() as temp:
                record["verifier"] = run(runner, Path(temp), version, bins[version], out/label, 1)
            if direct:
                # Each prover and its independent verifier must agree on circuit diagnostics.
                p, v = (record[phase]["profile"] for phase in ("wrapper", "verifier"))
                check(all(p[k] == v[k] for k in ("single_private_words", "single_and", "single_zero",
                                                 "single_imul", "single_bmul", "native_oracles",
                                                 "native_rounds", "outer_mul")), "circuit diagnostics differ")
            if version in (13, 14, 15, 16):
                for key in ("single_range_sources", "single_range_references"):
                    check(p[key] == v[key] > 0, "range table mismatch")
                check(p["single_range_sources"] <= p["single_range_references"], "invalid range table")
            check(record["sha256"] == runner.proof_hash(out/label/"proof.bin"), "proof changed")
            save(out/(label+".json"), record)
            print("Verified", label, record["wrapper"]["wrapper_prover_seconds"],
                  record["verifier"]["independent_verifier_seconds"], flush=True)
        if args.smoke:
            break
    if not args.smoke:
        for field in runner.FIELDS:
            label = f"{field}-v{second}"
            rejections = negatives(bins[second], bins[first], out/label,
                                   runner=runner if direct else None, version=second)
            save(out/(label+"-rejections.json"), rejections)
            print("Rejected", label, rejections, flush=True)


if __name__ == "__main__":
    main()
