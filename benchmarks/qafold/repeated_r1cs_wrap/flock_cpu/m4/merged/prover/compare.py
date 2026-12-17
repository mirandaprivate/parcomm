#!/usr/bin/env python3
"""Compare v7 prover variants on the same private opening in each field."""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    parser.add_argument("native_dir", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--stock-tree", type=Path,
                        help="stock BLAKE3 Flock tree for comparison with the complete M4 build")
    args = parser.parse_args()
    os.umask(0o077)
    args.tree = args.tree.resolve(strict=True)
    args.native_dir = args.native_dir.resolve(strict=True)
    args.baseline = args.baseline.resolve(strict=True)
    fast = (args.tree / "target/release/model_zk").resolve(strict=True)
    source = (args.stock_tree or args.tree).resolve(strict=True)
    sys.path.insert(0, str(source / "benchmarks/qafold/repeated_r1cs_wrap"))
    from profile_variants import fixture, run
    from run_outer import OPERATIONS, stage_statements, proof_hash, check_frame, require
    from test_outer import PUBLIC, negative_cases

    hash_key = OPERATIONS[0]
    require(hash_key in ("blake2s_compressions", "blake3_compressions"), "unexpected wire")
    b3 = hash_key == "blake3_compressions"
    require(args.threads > 0 and proof_hash(args.baseline) != proof_hash(fast), "check binaries and threads")
    args.logical_log, args.slots, args.dimension_log = 14, 8, 9
    args.output.mkdir(parents=True, exist_ok=False)
    for name in ("M4_LEVEL", "BORROW_SCHEDULE", "GFNI", "DIRECT_FRI", "FUSE_NTT", "CUT_LOG"):
        os.environ.pop("PARCOMM_" + name, None)
    for field in ("f65521-ext8", "koalabear-ext4"):
        records = {}
        variants = [("baseline", args.baseline), ("optimized", fast)]
        if args.stock_tree:
            require(b3 and (args.tree / "b3-v7-source.sha256").is_file(), "expected M4 BLAKE3 tree")
            require(proof_hash(source / "prover-reference/model_zk") == proof_hash(args.baseline),
                    "the verifier must come from the stock tree")
            variants = [("baseline", args.baseline), ("stock_caps", args.baseline),
                        ("m4_caps", args.tree / "prover-reference/model_zk"),
                        ("optimized_caps", fast)]
        elif b3 and not (args.tree / "b3-v7-source.sha256").is_file():
            variants.append(("optimized_caps", fast))
        if field == "koalabear-ext4":
            variants.reverse()
        with tempfile.TemporaryDirectory(prefix="v7-same-opening-") as tmp:
            scratch = Path(tmp)
            bundle = scratch / "native"
            config, native = fixture(args, field, scratch, bundle)
            original = tuple((bundle / name).read_bytes() for name in PUBLIC[:2])
            for label, exe in variants:
                folder = args.output / field / label
                folder.mkdir(parents=True)
                prior, expected, proof = [folder / name for name in PUBLIC]
                require(stage_statements(config, bundle, prior, expected) == original, "statement")
                print(field, label, "proving", flush=True)
                if label.endswith("_caps"):
                    os.environ["PARCOMM_CUT_LOG"] = "12"
                    cache = 256 << 20
                else:
                    os.environ.pop("PARCOMM_CUT_LOG", None)
                    cache = 0 if b3 and not (source / "b3-v7-source.sha256").is_file() else 32 << 20
                proc = run(scratch, 7, exe, args.threads, "wrap-outer",
                           bundle, prior, expected, proof, cache_bytes=cache)
                check_frame(proof, original, 7)
                require(proof.stat().st_size == proc["proof_bytes"], "invalid proof length")
                records[label] = dict(wrapper=proc, proof_sha256=proof_hash(proof),
                                      binary_sha256=proof_hash(exe))
                print(label, proc["wrapper_prover_seconds"], proc["spartan_and_joint_pcs_s"], flush=True)
        with tempfile.TemporaryDirectory(prefix="v7-public-only-") as tmp:
            for label, rec in records.items():
                folder = args.output / field / label
                files = [folder / name for name in PUBLIC]
                require(tuple(f.read_bytes() for f in files[:2]) == original, "statement changed")
                rec["verifier"] = run(Path(tmp), 7, args.baseline, 1, "verify-outer", *files)
                require(rec["verifier"]["proof_bytes"] == rec["wrapper"]["proof_bytes"]
                        and rec["proof_sha256"] == proof_hash(files[-1]), "proof changed")
                if label != "baseline":
                    rec["rejected"] = negative_cases(args.baseline, folder, Path(tmp),
                                                     ("bit_flip", "projection_flip"), version=7)
        for key in ("proof_bytes", "opening_queries_and_rows", "control_shards",
                    hash_key, "extension_products", "modular_sums", "dot_blocks"):
            require(all(rec["wrapper"][key] == records["baseline"]["wrapper"][key]
                        for rec in records.values()), key)
        result = dict(field=field, hash_key=hash_key, threads=args.threads, logical_log=args.logical_log,
                      native_bytes=native["proof_bytes"], verified=True, results=records)
        (args.output / (field + ".json")).write_text(json.dumps(result, indent=2) + "\n")
        print(field, "verified with the original binary", flush=True)


if __name__ == "__main__":
    main()
