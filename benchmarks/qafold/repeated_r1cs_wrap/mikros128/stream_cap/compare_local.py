#!/usr/bin/env python3
"""One private v16 input per field, verified by the other binary after deletion."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "single"))
from compare import REL, check, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tree", "native", "before", "after", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--joint", action="store_true",
                        help="compare two stream_cap builds at cut 14, with joint optimizations in the second")
    args = parser.parse_args()
    builds = ("stream_cap", "joint") if args.joint else ("v16", "stream_cap")
    os.umask(0o077)
    sys.path.insert(0, str(args.tree.resolve() / REL))
    import run_outer as runner
    from run_collection_wrap import CASES, SAMPLED_SHAPES, sample_matrices, save
    from test_outer import private_points

    for key in list(os.environ):
        if key.startswith("PARCOMM_"):
            del os.environ[key]
    os.environ.update(PARCOMM_OUTER_TREE_CACHE_BYTES=str(256 << 20), PARCOMM_STREAM_MASK="1",
                      PARCOMM_OUTER_TREE_PROFILE="1", PARCOMM_OUTER_CHIP_PROFILE="1",
                      PARCOMM_STREAM_CAP="1", RAYON_NUM_THREADS="1")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    binaries = [args.before.resolve(strict=True), args.after.resolve(strict=True)]
    hashes = [hashlib.sha256(b.read_bytes()).hexdigest() for b in binaries]
    check(hashes[0] != hashes[1], "identical binaries")
    save(out/"binaries.json", hashes)
    shapes = SAMPLED_SHAPES
    capacity = dict(slots=8, dimension_log=9, logical_log=17, max_entries=225 << 9)
    rows = []
    for field in runner.FIELDS:
        records = {}
        with tempfile.TemporaryDirectory(prefix="private-v16-") as temp:
            work = Path(temp)
            width = CASES[field][2]
            _, stream = sample_matrices(width, shapes)
            save(work/"description.json", dict(format="parcomm-dense-bva-stream-description",
                storage_dtype=f"i{width*8}", shapes=shapes, stream_bytes=len(stream),
                layout=dict(logical_entries=1 << (len(stream)//width-1).bit_length())))
            save(work/"capacity.json", capacity)
            save(work/"points.json", private_points(width, shapes))
            (work/"input.bin").write_bytes(stream)
            opts = argparse.Namespace(chunk_log=17, interleave_log=4, packed_log=4,
                terminal_log=17-(3 if width==1 else 2)-12, merged_switches=2, threads=4,
                field=field, bin=binaries[0], native_dir=args.native.resolve(),
                description=work/"description.json", input=str(work/"input.bin"),
                hidden_capacity=work/"capacity.json", private_points=work/"points.json", outer_version=16)
            bundle = work/"native"
            inner = runner.native_prove(opts, work, bundle)
            original = None
            for i in ([0, 1] if width == 1 else [1, 0]):
                label = f"{field}-{i}"
                print("Proving", label, flush=True)
                folder = out/label
                folder.mkdir()
                statements = runner.stage_statements(opts, bundle, folder/"zk-commitment.json", folder/"zk-claims.json")
                os.environ["PARCOMM_CUT_LOG"] = str(14 if args.joint else 12+2*i)
                w = run(runner, work, 16, binaries[i], folder, 4, bundle)
                runner.check_frame(folder/"proof.bin", statements, 16)
                prof = w["profile"]
                check((prof.get("merkle_stream_trees",0)>0) == (args.joint or bool(i)), "tree path")
                check(prof["stream_mask"] == 1 and w["decide_levels"] == 2, "mode")
                sig = [statements] + [w[k] for k in ("opening_queries_and_rows", "blake3_compressions",
                       "extension_products","modular_sums","dot_blocks","logical_port_words")]
                sig += [prof[k] for k in ("single_private_words","single_zero","single_and","single_imul","single_bmul")]
                check(original is None or original == sig, "input or circuit mismatch")
                if args.joint:
                    check(w["outer_merkle_hash"] == w["outer_fiat_shamir"] == "blake3-256", "hash suite")
                    if records:
                        first = next(iter(records.values()))["wrapper"]
                        check(first["proof_bytes"] == w["proof_bytes"], "different proof lengths")
                        check(first["profile"]["merkle_stream_trees"] == prof["merkle_stream_trees"],
                              "different tree schedules")
                original = sig
                records[i] = dict(shared_native=inner, wrapper=w, sha256=runner.proof_hash(folder/"proof.bin"))
        for i in (0, 1):
            label = f"{field}-{i}"
            with tempfile.TemporaryDirectory() as temp:
                v = run(runner, Path(temp), 16, binaries[1-i], out/label, 1)
            r = records[i]
            w, h = r["wrapper"], r["wrapper"]["profile"]
            check(runner.proof_hash(out/label/"proof.bin") == r["sha256"], "proof changed")
            check(v["proof_bytes"] == w["proof_bytes"], "proof size")
            save(out/(label+".json"), dict(r, verifier=v))
            rows.append(dict(field=field, build=builds[i], wrap_s=w["wrapper_prover_seconds"],
                merkle_build_s=h["merkle_build_s"], merkle_rebuild_s=h["merkle_rebuild_s"],
                streamed_trees=h.get("merkle_stream_trees",0), rebuilt_bytes=h["merkle_rebuilt_bytes"],
                peak_gib=w["peak_rss_kib"]/(1<<20), verify_s=v["independent_verifier_seconds"],
                proof_kib=w["proof_bytes"]/1024, prover_setup_s=w["circuit_setup_seconds"]+w["zk_setup_seconds"],
                verifier_setup_s=v["circuit_setup_seconds"]+v["zk_setup_seconds"],
                binary_sha256=hashes[i], proof_sha256=r["sha256"]))
            print("Cross-verified", label, rows[-1]["wrap_s"], flush=True)
            if args.joint:
                for name in ("native_shift_total_s", "native_shift_g_s", "native_shift_monster_s",
                             "native_iop_commit_s", "native_iop_intmul_s", "native_iop_bitand_s",
                             "spartan_and_joint_pcs_s"):
                    rows[-1][name] = h[name]
    with (out/"metrics.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
