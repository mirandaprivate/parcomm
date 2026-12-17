#!/usr/bin/env python3
"""Compare two implementations of the same single-packed proof on one shared opening per field."""
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile

# Reuse the single-packed fixture's numeric profile parser, GNU time runner
# and canonical frame digest. Both executables use exactly that wire format.
sys.path.append(str(Path(__file__).resolve().parents[1]))
from single.compare import BACKEND, MAGIC, REL, check, digest, run

WIRE = 10
VARIANTS = ("single", "implicit")
STATEMENTS = ("zk-commitment.json", "zk-claims.json")
PROFILES = ("single_private_words", "single_and", "single_zero", "single_imul",
            "single_bmul", "outer_mul", "native_oracles", "native_rounds")
OPERATIONS = ("opening_queries_and_rows", "decide_levels", "blake3_compressions",
              "extension_products", "modular_sums", "dot_blocks", "hash_batches",
              "product_batches", "sum_batches", "dot_batches", "logical_port_words",
              "physical_port_words", "control_shards", "proof_bytes")
NEGATIVES = ("corruption", "value_digest")


def workload(data):
    return ([data[k] for k in OPERATIONS], [data["profile"][k] for k in PROFILES],
            data["profile"]["retained_basefold_bytes"])


def public_files(runner, folder, sha):
    check({p.name for p in folder.iterdir()} == {*STATEMENTS, "proof.bin"}
          and all(p.is_file() and not p.is_symlink() for p in folder.iterdir()), "unexpected files")
    statements = tuple((folder / name).read_bytes() for name in STATEMENTS)
    proof = folder / "proof.bin"
    runner.check_frame(proof, statements, WIRE)
    check(runner.proof_hash(proof) == sha, "proof was modified")
    return statements


def check_other_binary(runner, exe, folder, sha):
    """Untimed interoperability and negative checks, after all timed work."""
    statements = public_files(runner, folder, sha)
    raw = (folder / "proof.bin").read_bytes()
    with tempfile.TemporaryDirectory(prefix="cross-check-") as temp:
        prior, claims, proof = (Path(temp) / name for name in (*STATEMENTS, "proof.bin"))
        prior.write_bytes(statements[0])
        for case in ("valid", *NEGATIVES):
            payload = statements[1]
            encoded = raw
            if case == "corruption":
                encoded = raw[:-1] + bytes([raw[-1] ^ 1])
            if case == "value_digest":
                public = json.loads(payload)
                old = public[case]
                public[case] = f"{int(old[0], 16) ^ 1:x}" + old[1:]
                payload = json.dumps(public, separators=(",", ":")).encode()
                # A valid frame forces rejection beyond the outer digest check.
                encoded = MAGIC + digest((statements[0], payload)) + raw[40:]
            claims.write_bytes(payload)
            proof.write_bytes(encoded)
            runner.check_frame(proof, (statements[0], payload), WIRE)
            result = subprocess.run([exe, "verify-outer", prior, claims, proof], capture_output=True,
                                    stdin=subprocess.DEVNULL, env=dict(os.environ, RAYON_NUM_THREADS="1"))
            if case == "valid":
                check(result.returncode == 0, "cross-verification failed")
                data = json.loads(result.stdout)
                runner.check_fri_policy(data)
                check(data["verified"] is True and data["zk"] is True and data["backend"] == BACKEND
                      and data["batch_logs"] == [0, 0, 0] and data["proof_bytes"] == len(raw)
                      and proof.read_bytes() == raw, "incompatible cross-verifier")
            else:
                check(result.returncode == 1 and b"Error:" in result.stderr
                      and b"panicked" not in result.stderr, f"invalid rejection for {case}")


def measure_field(args, runner, field, bins, out, order):
    from run_collection_wrap import CASES, SAMPLED_SHAPES, SHAPES, sample_matrices, save
    from test_outer import private_points

    if args.sampled:
        capacity = dict(slots=8, dimension_log=9, logical_log=14, max_entries=14400)
        shapes, interleave = SAMPLED_SHAPES, 3
    else:
        capacity = dict(slots=2, dimension_log=5, logical_log=10, max_entries=900)
        shapes, interleave = SHAPES, 2
    log = capacity["logical_log"]
    records = {}
    with tempfile.TemporaryDirectory(prefix="private-opening-") as temp:
        work = Path(temp)
        width = CASES[field][2]
        _, stream = sample_matrices(width, shapes)
        save(work / "description.json", dict(format="parcomm-dense-bva-stream-description",
             storage_dtype=f"i{width * 8}", shapes=shapes, stream_bytes=len(stream),
             layout=dict(logical_entries=1 << (len(stream) // width - 1).bit_length())))
        save(work / "capacity.json", capacity)
        save(work / "points.json", private_points(width, shapes))
        (work / "input.bin").write_bytes(stream)
        opts = argparse.Namespace(chunk_log=log, interleave_log=interleave, packed_log=4,
            terminal_log=log - (3 if width == 1 else 2) - 3 * interleave, merged_switches=2,
            threads=args.threads, field=field, bin=bins["single"], native_dir=args.native.resolve(),
            description=work / "description.json", input=str(work / "input.bin"),
            hidden_capacity=work / "capacity.json", private_points=work / "points.json",
            outer_version=WIRE)
        bundle = work / "shared"
        native = runner.native_prove(opts, work, bundle)
        save(out / f"{field}-native.json", dict(field=field, native=native, capacity=capacity,
                                                sampled=args.sampled, order=order))
        original = None
        for variant in order:
            print("Proving", field, variant, flush=True)
            folder = out / f"{field}-{variant}"
            folder.mkdir()
            statements = runner.stage_statements(opts, bundle, *(folder / name for name in STATEMENTS))
            data = run(runner, work, WIRE, bins[variant], folder, args.threads, bundle)
            proof = folder / "proof.bin"
            sha = runner.proof_hash(proof)
            check(public_files(runner, folder, sha) == statements, "prover changed statement")
            check(stream[:64] not in proof.read_bytes(), "raw input in proof")
            current = (statements, workload(data))
            check(original is None or current == original, "different workload or proof size")
            original = current
            records[variant] = dict(field=field, variant=variant, wrapper=data, sha256=sha,
                                    tree_cache_mib=256)
    # No private opening files remain when a fresh verifier process runs.
    for variant in order:
        folder = out / f"{field}-{variant}"
        record = records[variant]
        print("Verifying", field, variant, flush=True)
        with tempfile.TemporaryDirectory() as temp:
            record["verifier"] = run(runner, Path(temp), WIRE, bins[variant], folder, 1)
        check(public_files(runner, folder, record["sha256"]) == original[0], "changed statement")
        save(out / f"{folder.name}.json", record)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("tree", "native", *VARIANTS, "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--sampled", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit-gib", type=int, default=24)
    args = parser.parse_args()
    check(args.threads > 0 and args.limit_gib >= 0, "invalid resource limits")
    os.umask(0o077)
    sys.path.insert(0, str(args.tree.resolve(strict=True) / REL))
    import run_outer as runner
    from run_collection_wrap import save

    check(runner.BACKENDS[WIRE] == BACKEND, "expected the single-packed runner")
    if args.limit_gib:
        _, hard = resource.getrlimit(resource.RLIMIT_AS)
        resource.setrlimit(resource.RLIMIT_AS, (args.limit_gib << 30, hard))
    for key in list(os.environ):
        if key.startswith("PARCOMM_"):
            del os.environ[key]
    os.environ.update(PARCOMM_OUTER_TREE_CACHE_BYTES=str(256 << 20),
                      PARCOMM_OUTER_CHIP_PROFILE="1", RAYON_NUM_THREADS="1", LC_ALL="C")
    bins = {name: getattr(args, name).resolve(strict=True) for name in VARIANTS}
    hashes = {name: runner.proof_hash(path) for name, path in bins.items()}
    check(len(set(hashes.values())) == 2, "expected distinct executables")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    save(out / "binaries.json", hashes)
    # Sequential processes, reversing the order for the second field.
    records = {}
    for i, field in enumerate(runner.FIELDS):
        order = VARIANTS if i % 2 == 0 else VARIANTS[::-1]
        records[field] = measure_field(args, runner, field, bins, out, order)
    for field, pair in records.items():
        for variant, other in zip(VARIANTS, reversed(VARIANTS)):
            name = f"{field}-{variant}"
            print("Cross-checking", name, "with", other, flush=True)
            sha = pair[variant]["sha256"]
            check_other_binary(runner, bins[other], out / name, sha)
            save(out / f"{name}-cross.json", dict(verifier=other, sha256=sha, verified=True,
                                                   rejected=NEGATIVES))
    check(all(runner.proof_hash(path) == hashes[name] for name, path in bins.items()),
          "binary changed during comparison")


if __name__ == "__main__":
    main()
