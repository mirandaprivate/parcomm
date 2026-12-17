"""Compare masked wrappers on exactly one private QAFold bundle per field (no models)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

WRAP = Path("benchmarks/qafold/repeated_r1cs_wrap")
CAPACITY = dict(slots=8, dimension_log=9, logical_log=14, max_entries=14400)
PROFILE = re.compile(rb"(?:chip=\d+ log_instances=\d+ step_and=\d+ step_linear=\d+ step_imul=\d+ trace_elements=\d+"
                     rb"|m4_chip=\d+ populate_and_prove_s=[\d.]+"
                     rb"|(?:m4_links|masked_m4_and_links|spartan_and_joint_pcs)_s=[\d.]+)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    parser.add_argument("native", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--variant", action="append", required=True, help="VERSION=/path/to/model_zk")
    parser.add_argument("--threads", type=int, default=4)
    opts = parser.parse_args()
    os.umask(0o077)
    sys.path.insert(0, str(opts.tree.resolve() / WRAP))
    import run_outer as runner
    from run_collection_wrap import CASES, SAMPLED_SHAPES, sample_matrices, save
    from test_outer import check_public, negative_cases, private_points

    variants = [(int(key), Path(path).resolve(strict=True))
                for key, path in (v.split("=", 1) for v in opts.variant)]
    if len(set(v for v, _ in variants)) != len(variants) or variants[0][0] != 7:
        raise ValueError("specify v7 first, then one or more new variants, each once")
    for key in list(os.environ):
        if key.startswith("PARCOMM_"):
            del os.environ[key]
    os.environ.update(PARCOMM_OUTER_TREE_CACHE_BYTES=str(256 << 20), PARCOMM_M4_LEVEL="4",
                      PARCOMM_OUTER_CHIP_PROFILE="1", RAYON_NUM_THREADS="1")
    out = opts.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    save(out / "binaries.json", {str(v): hashlib.sha256(exe.read_bytes()).hexdigest()
                                 for v, exe in variants})
    original_run = subprocess.run
    for field in runner.FIELDS:
        with tempfile.TemporaryDirectory(prefix="packing-") as temp:
            work = Path(temp)
            width = CASES[field][2]
            _, stream = sample_matrices(width, SAMPLED_SHAPES)
            save(work / "description.json", dict(format="parcomm-dense-bva-stream-description",
                 storage_dtype=f"i{width * 8}", shapes=SAMPLED_SHAPES, stream_bytes=len(stream),
                 layout=dict(logical_entries=1 << (len(stream) // width - 1).bit_length())))
            save(work / "capacity.json", CAPACITY)
            save(work / "points.json", private_points(width, SAMPLED_SHAPES))
            (work / "input.bin").write_bytes(stream)
            config = dict(chunk_log=14, interleave_log=3, packed_log=4, merged_switches=2,
                          terminal_log=2 if width == 1 else 3)
            args = argparse.Namespace(**config, threads=opts.threads, field=field, bin=variants[0][1],
                native_dir=opts.native.resolve(), description=work / "description.json",
                input=str(work / "input.bin"), hidden_capacity=work / "capacity.json",
                private_points=work / "points.json", outer_version=7)
            source = work / "shared"
            native = runner.native_prove(args, work, source)
            original = {}
            table_sums = {}
            for version, exe in variants:
                args.outer_version, args.bin = version, exe
                label = f"{field}-v{version}"
                public = out / label
                public.mkdir()
                profile = []

                def reuse(current, _, bundle):
                    runner.require(current.merged_switches == 2 and current.terminal_log == config["terminal_log"],
                                   "unexpected schedule")
                    shutil.copytree(source, bundle)
                    return native.copy()

                def measured(command, **kwargs):
                    if "wrap-outer" not in command:
                        return original_run(command, **kwargs)
                    kwargs["stderr"] = subprocess.PIPE
                    result = original_run(command, **kwargs)
                    profile.extend(line.decode() for line in result.stderr.splitlines() if PROFILE.fullmatch(line))
                    return result

                print("Proving", label, flush=True)
                with patch.object(runner, "native_prove", reuse), patch.object(subprocess, "run", measured):
                    record = runner.prove_and_verify(args, work, public)
                check_public(public, field, CAPACITY, opts.threads, record, [stream[:64]], version,
                             config=dict(config, query_rf_bits=100))
                outer = record["wrapper"]
                signature = {key: outer[key] for key in ("blake3_compressions", "extension_products",
                             "dot_blocks", "opening_queries_and_rows")}
                signature["statements"] = [hashlib.sha256((public / f).read_bytes()).hexdigest()
                                           for f in ("zk-commitment.json", "zk-claims.json")]
                if not original:
                    original = signature
                runner.require(signature == original, "different workload or statement")
                # The v8 and v9 control code adds one only in coefficient 0.
                # v7 also emits additions with zero in the other coefficients.
                table_sums[version] = outer["modular_sums"]
                if version >= 8:
                    degree = 8 if width == 1 else 4
                    eliminated = table_sums[7] - table_sums[version]
                    # Two product tables for columns, two for each of four row shifts.
                    runner.require(eliminated == 10 * CAPACITY["slots"] * CAPACITY["dimension_log"] * (degree - 1),
                                   f"unexpected change of sum count: {table_sums}")
                runner.require(any(line.startswith("chip=") for line in profile), "missing chip metrics")
                record.update(profile=profile, shared_native=True, m4_level=4, tree_cache_mib=256)
                save(out / (label + ".json"), record)
                print("Verified", label, round(outer["wrapper_prover_seconds"], 3), flush=True)

    # Private files have been discarded. Test the independent verifier on public files alone.
    for field in runner.FIELDS:
        for version, exe in variants[1:]:
            label = f"{field}-v{version}"
            public = out / label
            with tempfile.TemporaryDirectory(prefix="tamper-") as temp:
                rejected = negative_cases(exe, public, Path(temp),
                                          ("bit_flip", "projection_flip", "switch_policy"), version=version)
            for other, verifier in variants:
                if other == version:
                    continue
                result = subprocess.run([verifier, "verify-outer", public / "zk-commitment.json",
                    public / "zk-claims.json", public / "proof.bin"], capture_output=True)
                runner.require(result.returncode > 0, "wrong protocol accepted or verifier crashed")
                rejected.append(f"v{other}")
            save(out / (label + "-rejections.json"), rejected)
            print("Rejected", label, rejected, flush=True)


if __name__ == "__main__":
    main()
