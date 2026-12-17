#!/usr/bin/env python3
"""Exercise the outer wrapper once per field on synthetic hidden collections.

Run with a fresh --out directory. Each field leaves just the three public
verifier inputs. Keep --out/summary.json local as it contains timings.
Use --sampled for the larger fixture and --negative for independent verifier
rejection tests. No negative test generates a new proof.
"""
import argparse
import hashlib
from blake3 import blake3
import json
import math
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile

from export_paths import Field, canonical, require
from run_collection_wrap import CASES, SAMPLED_SHAPES, SHAPES, load, sample_matrices, save

RUNNER = Path(__file__).resolve().with_name("run_outer.py")
PUBLIC = ("zk-commitment.json", "zk-claims.json", "proof.bin")
CONFIG = dict(chunk_log=10, interleave_log=1, packed_log=4, terminal_log=7, query_rf_bits=100)


def binding(public, claims, version=1):
    # Independently reconstruct the transcript binding from the two records.
    prefix = f"ParComm/M4/collection-v4/outer-matrix/v{version}PCB3V{version:03}".encode()
    parameters = [14, 14, 16, 16, 10] if version >= 3 else [14, 14, 16]
    if version >= 5:
        parameters.extend([127, 128])
    if version >= 6:
        parameters.extend([2, 32])
    if version == 7:
        parameters.extend([39, 4])
    return blake3(prefix + bytes(parameters) + canonical([public, claims])).digest()


def private_points(width, shapes):
    field = Field(2 * width)

    def coordinates(size):
        return [list(field.encode([secrets.randbelow(field.prime) for _ in range(field.degree)]))
                for _ in range((size - 1).bit_length())]

    return [dict(row=coordinates(rows), col=coordinates(cols), value=[0] * 16)
            for rows, cols in shapes]


def check_public(output, name, capacity, threads, record, markers, version=1, *, config=None):
    require(not output.is_symlink() and {p.name for p in output.iterdir()} == set(PUBLIC)
            and all(p.is_file() and not p.is_symlink() for p in output.iterdir()),
            "expected only the three regular public verifier inputs")
    prior, expected, proof = [output / filename for filename in PUBLIC]
    public, claims = load(prior), load(expected)
    require(prior.read_bytes() == canonical(public) and expected.read_bytes() == canonical(claims),
            "noncanonical public statement")
    require(set(public) == {"version", "field", "capacity", "config", "parameter_digest",
                            "digest", "shape_digest"} and public["version"] == 4
            and public["field"] == name and public["capacity"] == capacity
            and public["config"] == (config or CONFIG) and set(claims) == {"point_digest", "value_digest"},
            "unexpected public statement fields or parameters")
    digests = [public["parameter_digest"], public["digest"], public["shape_digest"],
               claims["point_digest"], claims["value_digest"]]
    require(all(isinstance(d, str) and len(d) == 64
                and all(c in "0123456789abcdef" for c in d) for d in digests)
            and len(set(digests)) == len(digests), "invalid public digests")
    backend = f"parcomm-matrix-outer-v{version}"
    require(record["field"] == name and record["backend"] == backend
            and record["wrapper"]["backend"] == record["verifier"]["backend"] == backend
            and record["zk"] is True and record["verified"] is True
            and record["prover_threads"] == threads and record["verifier_threads"] == 1
            and record["verifier"]["verified"] is True
            and record["proof_bytes"] == proof.stat().st_size > 0,
            "independent outer verification missing or inconsistent")
    encoded = proof.read_bytes()
    require(hashlib.sha256(encoded).hexdigest() == record["proof_sha256"], "wrong verified proof")
    require(encoded[:8] == f"PCB3V{version:03}".encode()
            and encoded[8:40] == binding(public, claims, version)
            and int.from_bytes(encoded[40:48], "little") == len(encoded) - 48 > (16 if version >= 5 else 0),
            "invalid proof framing or statement binding")
    # Detect accidental raw disclosure. The ZK property depends on the protocol.
    require(all(marker not in encoded for marker in markers), "raw private input in proof")


def check_metrics(record, sampled, version=1):
    native, outer, verifier = record["native"], record["wrapper"], record["verifier"]
    require(outer["blake3_compressions"] > 0 and outer["extension_products"] > 0
            and outer["modular_sums"] > 0 and outer["physical_port_words"] < outer["logical_port_words"],
            "missing repeated template or shared sources")
    if version >= 5:
        for receipt in (outer, verifier):
            require(receipt["outer_pcs"] == "masked-additive-fri-ghash128"
                    and receipt["fri_queries"] == 232 and receipt["fri_log_inverse_rate"] == 1,
                    "incorrect masked additive FRI policy")
        hash_limit = 32768 if version >= 6 else 16384
        require(outer["hash_batches"] == (outer["blake3_compressions"] + hash_limit - 1) // hash_limit,
                "incorrect hash batch count")
    if version >= 3:
        # The small test cases may never call a 128- or 256-term dot.
        blocks, batches = outer["dot_blocks"], outer["dot_batches"]
        require(type(blocks) is int and blocks >= 0 and type(batches) is int
                and batches == (blocks + 1023) // 1024, "incorrect dot batch count")
    if sampled:
        queries, rows = outer["opening_queries_and_rows"][0]
        require(0 < queries < rows and outer["decide_levels"] > 0, "missing sampled Merkle opening")
    require(math.isclose(record["total_prover_seconds"],
                         native["total_prover_seconds"] + outer["wrapper_prover_seconds"])
            and math.isclose(record["prover_setup_seconds"],
                             native["setup_seconds"] + outer["circuit_setup_seconds"] + outer["zk_setup_seconds"])
            and math.isclose(record["verifier_setup_seconds"],
                             verifier["circuit_setup_seconds"] + verifier["zk_setup_seconds"])
            and record["independent_verifier_seconds"] == verifier["independent_verifier_seconds"]
            and record["peak_rss_kib"] == max(native["peak_rss_kib"], outer["peak_rss_kib"]),
            "inconsistent prover, verifier, setup or peak memory accounting")


def negative_cases(exe, output, private, cases=None, *, version=1):
    altered = private / "altered"
    rejected = []
    defaults = ("digest", "shape_digest", "point_digest", "value_digest",
                "bit_flip", "truncated", "trailing", "raw_body", "rebound_value")
    if version >= 5:
        defaults += ("projection_flip",)
    if load(output / PUBLIC[0])["config"].get("merged_switches"):
        defaults += ("switch_policy",)
    for case in cases or defaults:
        files = [output / filename for filename in PUBLIC]
        if case == "switch_policy":
            # Both geometries are legal. Rebinding an existing proof to a
            # different switch count must still fail.
            index = 0
            changed = load(files[0])
            config = changed["config"]
            previous = config["merged_switches"]
            config["merged_switches"] = 3 - previous
            config["terminal_log"] += (previous - config["merged_switches"]) * config["interleave_log"]
            altered.write_bytes(canonical(changed))
        elif case.endswith("_digest") or case == "digest":
            index = int(case in ("point_digest", "value_digest"))
            changed = load(files[index])
            old = changed[case]
            changed[case] = f"{int(old[0], 16) ^ 1:x}" + old[1:]
            altered.write_bytes(canonical(changed))
        else:
            index = 2
            data = bytearray(files[index].read_bytes())
            if case == "bit_flip":
                data[len(data) // 2] ^= 1
            elif case == "projection_flip":
                require(version >= 5 and len(data) > 64, "missing masked projection")
                data[48] ^= 1
            elif case == "truncated":
                data.pop()
            elif case == "raw_body":
                del data[:48]
            elif case == "rebound_value":
                # A prover can rewrite the untrusted header. Exercise the actual
                # Fiat-Shamir and circuit checks under a new, well-formed digest.
                changed = load(files[1])
                old = changed["value_digest"]
                changed["value_digest"] = f"{int(old[0], 16) ^ 1:x}" + old[1:]
                files[1] = private / "new-claims.json"
                files[1].write_bytes(canonical(changed))
                data[8:40] = binding(load(files[0]), changed, version)
            else:
                data.append(0)
            altered.write_bytes(data)
        files[index] = altered
        proc = subprocess.run([exe, "verify-outer", *files], cwd=private,
                              env=dict(os.environ, RAYON_NUM_THREADS="1"),
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        message = proc.stdout.lower()
        require(proc.returncode == 1 and b"error:" in message and b"panicked" not in message
                and b'"verified":true' not in message.replace(b" ", b"")
                and b"verified=true" not in message, f"did not cleanly reject {case}")
        if case in ("rebound_value", "bit_flip", "projection_flip"):
            require(b"control_shards=" in message and b"outer statement mismatch" not in message,
                    f"{case} failed before checking the proof body")
        if index != 2:
            require(not any(s in message for s in (b"at line ", b"noncanonical", b"invalid hex",
                                                    b"unknown field", b"invalid type")),
                    f"{case} failed parsing instead of verification")
        rejected.append(case)
    return rejected


def run_case(args, name, capacity):
    width = CASES[name][2]
    shapes = SAMPLED_SHAPES if args.sampled else SHAPES
    _, stream = sample_matrices(width, shapes)
    active = len(stream) // width
    output = args.out / name
    before = set(args.out.iterdir())
    with tempfile.TemporaryDirectory(prefix="outer-fixture-") as tmp:
        private = Path(tmp).resolve()
        scratch = private / "scratch"
        scratch.mkdir()
        description = private / "description.json"
        save(description, dict(format="parcomm-dense-bva-stream-description",
                               storage_dtype=f"i{8 * width}", shapes=shapes, stream_bytes=len(stream),
                               layout=dict(logical_entries=1 << (active - 1).bit_length())))
        save(private / "capacity.json", capacity)
        command = [sys.executable, "-B", RUNNER, "--bin", args.bin, "--native-dir", args.native_dir,
                   "--outer-version", args.outer_version,
                   "--field", name, "--description", description, "--hidden-capacity",
                   private / "capacity.json", "--output", output, "--threads", args.threads]
        config = CONFIG.copy()
        if args.merged_switches:
            column_log = 2
            terminal_log = capacity["logical_log"] - (3 if width == 1 else 2) - (1 + args.merged_switches) * column_log
            config.update(interleave_log=column_log, merged_switches=args.merged_switches, terminal_log=terminal_log)
        for key, value in config.items():
            if key != "query_rf_bits" and not (key == "terminal_log" and args.merged_switches):
                command.extend(["--" + key.replace("_", "-"), value])
        markers = [stream[:32]]
        if width == 1:
            command.extend(["--input", "-"])
            stdin = stream
        else:
            points = private_points(width, shapes)
            save(private / "points.json", points)
            markers.extend(bytes(x) for point in points for x in point["row"] + point["col"])
            (private / "input.bin").write_bytes(stream)
            command.extend(["--input", private / "input.bin", "--private-points", private / "points.json"])
            stdin = b""
        proc = subprocess.run(list(map(str, command)), cwd=private, input=stdin, capture_output=True,
                              env=dict(os.environ, TMPDIR=str(scratch)))
        require(not any(scratch.iterdir()), "temporary native data left behind")
        expected = before | {output} if proc.returncode == 0 else before
        require(set(args.out.iterdir()) == expected, "unexpected output staging files")
        # Avoid forwarding private stdout or stderr to the public test log.
        for marker in markers:
            for pattern in (marker, marker.hex().encode(), canonical(list(marker))):
                require(pattern not in proc.stdout and pattern not in proc.stderr,
                        "private fixture data in runner diagnostics")
        if proc.returncode:
            for phase in ("native", "wrapper", "verifier"):
                if proc.stderr.startswith(f"run_outer: {phase} failed".encode()):
                    raise ValueError(f"{name} {phase} failed")
            raise ValueError(f"{name} runner failed with exit code {proc.returncode}")
        record = json.loads(proc.stdout)
        check_public(output, name, capacity, args.threads, record, markers, args.outer_version, config=config)
        if args.merged_switches:
            require(record["wrapper"]["decide_levels"] == args.merged_switches
                    and record["native"]["plan"]["terminal_log"] == config["terminal_log"],
                    "wrong switch count or terminal size")
        check_metrics(record, args.sampled, args.outer_version)
    return dict(record, sampled=args.sampled, rejected=None if args.negative else [])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("--outer-version", type=int, choices=(1, 2, 3, 4, 5, 6, 7), default=1,
                        help="require this outer prover and verifier version (default 1)")
    parser.add_argument("--native-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--sampled", action="store_true")
    parser.add_argument("--merged-switches", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--negative", action="store_true")
    parser.add_argument("--case", choices=CASES)
    args = parser.parse_args()
    require(args.threads > 0, "threads must be positive")
    require(not args.merged_switches or args.outer_version == 5, "merged test requires v5")
    args.bin = args.bin.resolve(strict=True)
    args.native_dir = args.native_dir.resolve(strict=True)
    args.out = args.out.resolve()
    names = [args.case] if args.case else list(CASES)
    binaries = [args.bin] + [args.native_dir / CASES[name][0] for name in names]
    require(RUNNER.is_file() and all(p.is_file() and os.access(p, os.X_OK) for p in binaries),
            "missing runner or executable")
    capacity = dict(slots=2, dimension_log=7 if args.sampled else 5,
                    logical_log=13 if args.sampled else 10, max_entries=7200 if args.sampled else 900)
    os.umask(0o077)
    args.out.mkdir(parents=True, exist_ok=False)
    results = []
    for name in names:
        record = run_case(args, name, capacity)
        results.append(record)
        # Preserve the independent acceptance receipt even if a later check fails.
        save(args.out / "summary.json", results)
        if args.negative:
            with tempfile.TemporaryDirectory(prefix="outer-negative-") as tmp:
                record["rejected"] = negative_cases(args.bin, args.out / name, Path(tmp).resolve(),
                                                    version=args.outer_version)
            save(args.out / "summary.json", results)
        print(json.dumps(dict(field=name, sampled=args.sampled, verified=True,
                              proof_bytes=record["proof_bytes"], rejected=record["rejected"])), flush=True)
    print("ALL_REQUESTED_OUTER_WRAPS_VERIFIED")


if __name__ == "__main__":
    main()
