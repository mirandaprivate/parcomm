#!/usr/bin/env python3
"""Run one CPU artifact case on Linux or WSL. Keep the output directory private."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
CONVERTER = ROOT / "preprocessing/modelconvert.py"
CAPACITIES = ROOT / "benchmarks/qafold_zk/model-capacities.json"
REGISTRATION_BACKEND = "parcomm-section6-registration-wiring-v6"
OPENING_BACKEND = "parcomm-section6-joint-wiring-v6"


class Case(NamedTuple):
    field: str
    family: str
    dtype: str
    packed_log: int
    terminal_log: int
    aux_log: int


CASES = {
    "8B-8bit": Case("f65521", "llama-w8a8", "i8", 4, 10, 7),
    "8B-16bit": Case("koalabear", "llama-bf16", "i16", 4, 11, 7),
    "70B-8bit": Case("f65521", "llama-w8a8", "i8", 6, 13, 8),
    "70B-16bit": Case("koalabear", "llama-bf16", "i16", 6, 14, 7),
}

EXAMPLES = """Examples (use a new output directory each time)
  python3 scripts/run.py smoke --backend dory --output runs/dory-smoke
  python3 scripts/run.py smoke --backend qafold-zk --output runs/qa-smoke
  python3 scripts/run.py model --backend dory --case 8B-8bit \\
      --manifest data/model.manifest.json --bva data/model.bva.i8 --output runs/dory
  python3 scripts/run.py model --backend qafold-zk --case 8B-8bit \\
      --description data/description.json --bva data/model.bva.i8 --output runs/qa

For either model command, use --input CHECKPOINT instead of the prepared files
to stream a local safetensors checkpoint. The smoke runs need no checkpoint.
QAFold-ZK smoke chooses the field by bit width. Dory smoke uses generated i8 data.
"""


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, epilog=EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=["build", "test", "smoke", "model"])
    parser.add_argument(
        "--backend",
        choices=["dory", "qafold-zk", "jolt", "qafold"],
        required=True,
        help="dory (also jolt), qafold-zk (Section 6), or qafold (legacy native only)",
    )
    parser.add_argument("--case", choices=CASES, default="8B-8bit")
    parser.add_argument("--input", type=Path, help="Local safetensors checkpoint directory")
    parser.add_argument("--bva", type=Path, help="Prepared dense BVA file")
    parser.add_argument("--manifest", type=Path, help="Dory converter manifest for --bva")
    parser.add_argument("--description", type=Path, help="QAFold stream description for --bva")
    parser.add_argument("--output", type=Path, required=True, help="New private results directory")
    parser.add_argument(
        "--threads", type=int, help="Prover threads (model default 64, legacy QAFold 48)"
    )
    parser.add_argument(
        "--interleave-log",
        type=int,
        choices=range(8),
        help="Legacy QAFold column log (default 7, 0 selects the historical chunked layout)",
    )
    parser.add_argument(
        "--target-dir", type=Path, help="Build root with a subdirectory per backend"
    )
    args = parser.parse_args(argv)
    args.dory = args.backend in ("dory", "jolt")
    args.model = CASES[args.case]

    if args.threads is None:
        if args.action == "smoke":
            args.threads = 4 if args.backend == "qafold-zk" else 2
        else:
            args.threads = 48 if args.backend == "qafold" else 64
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.interleave_log is not None and args.backend == "qafold-zk":
        parser.error("--interleave-log only applies to the legacy qafold backend")
    if args.interleave_log is None:
        args.interleave_log = 7

    prepared = args.bva or args.manifest or args.description
    if args.action != "model":
        if prepared:
            parser.error("prepared files require the model action")
    elif args.input is not None:
        if prepared or not args.input.is_dir():
            parser.error("use an existing --input directory or a pair of prepared files")
    else:
        metadata = args.manifest if args.dory else args.description
        extra = args.description if args.dory else args.manifest
        if (
            extra
            or not metadata
            or not args.bva
            or not metadata.is_file()
            or not args.bva.is_file()
        ):
            option = "--manifest" if args.dory else "--description"
            parser.error(f"model requires --input DIR or existing {option} JSON and --bva FILE")
    return args


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(path.read_bytes())


def save_json(path, record):
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


class Run:
    """Keep commands, logs and any private proof inputs in one fresh directory."""

    def __init__(self, args):
        self.out = args.output.resolve()
        self.out.mkdir(mode=0o700, parents=True, exist_ok=False)
        self.history = []
        self.env = os.environ.copy()
        self.toolchain = "nightly-2026-03-21" if args.dory else "1.97.1"
        subdir = "jolt" if args.dory else args.model.field
        if args.target_dir is not None:
            self.target = args.target_dir.resolve() / subdir
        elif self.env.get("CARGO_TARGET_DIR"):
            self.target = Path(self.env["CARGO_TARGET_DIR"]).resolve()
        else:
            self.target = ROOT / "build" / subdir
        self.env.update(CARGO_TARGET_DIR=str(self.target), RAYON_NUM_THREADS=str(args.threads))
        if not args.dory:
            self.env.setdefault("RUSTFLAGS", "-Ctarget-cpu=native")
        if args.backend == "qafold-zk":
            self.env.update(
                PARCOMM_STREAM_MASK="1",
                PARCOMM_STREAM_CAP="1",
                PARCOMM_CUT_LOG="14",
                PARCOMM_OUTER_TREE_CACHE_BYTES="268435456",
            )
        self.cargo = ["cargo", "+" + self.toolchain]
        # The optional native registry mirror does not cover the outer workspace.
        if args.backend != "qafold-zk":
            prefix = "jolt" if args.dory else "qafold"
            config = ROOT / f".cargo/{prefix}-vendor-config.toml"
            mirror = ROOT / ("dependencies-jolt" if args.dory else "dependencies")
            if config.is_file() and mirror.is_dir():
                self.cargo += ["--config", str(config), "--offline"]
        save_json(
            self.out / "configuration.json",
            {
                "backend": args.backend,
                **(
                    {
                        "registration_backend": REGISTRATION_BACKEND,
                        "opening_backend": OPENING_BACKEND,
                    }
                    if args.backend == "qafold-zk"
                    else {}
                ),
                "case": args.case,
                "threads": args.threads,
                "toolchain": self.toolchain,
                "runs": 1,
                "input": str(args.input),
                "bva": str(args.bva) if args.bva else None,
                "rustflags": self.env.get("RUSTFLAGS", ""),
                "interleave_log": args.interleave_log if args.backend == "qafold" else None,
            },
        )

    def record(self, command):
        command = list(map(str, command))
        self.history.append(command)
        save_json(self.out / "commands.json", self.history)
        return command

    def with_resources(self, label, command):
        """Keep GNU time output separate from each Section 6 command's JSON."""
        return ["/usr/bin/time", "-v", "-o", self.out / f"{label}.time", *command]

    def execute(self, label, command, *, verifier=False, stdout=None, merge_stderr=False):
        path = stdout or self.out / f"{label}.log"
        env = self.env if not verifier else dict(self.env, RAYON_NUM_THREADS="1")
        print(f"Running {label}", flush=True)
        with path.open("xb") as log, (self.out / f"{label}.err").open("xb") as err:
            subprocess.run(
                self.record(command),
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT if merge_stderr else err,
                check=True,
            )
        return path

    def bench_binary(self, alias, name):
        """Use the exact executable Cargo reports, including for streamed stdin."""
        log = self.execute(
            f"build-{alias}", [*self.cargo, alias, "--no-run", "--message-format=json"]
        )
        with log.open() as lines:
            for line in lines:
                record = json.loads(line)
                if (
                    record.get("reason") == "compiler-artifact"
                    and record["target"]["name"] == name
                    and record.get("executable")
                ):
                    if name == "qafold_zk":
                        require(
                            "preprocessed-wiring" in record.get("features", []),
                            "qafold_zk must use preprocessed-wiring",
                        )
                    return Path(record["executable"])
        raise RuntimeError(f"Cargo did not report a {name} executable in {log}")


def run_dory(run, args):
    common = ["--locked", "--manifest-path", ROOT / "Cargo.toml"]
    if args.action == "test":
        for test in ["packed_eo_short_int", "matrix_collection_e2e"]:
            run.execute(
                test,
                [
                    *run.cargo,
                    "test",
                    "--release",
                    *common,
                    "-p",
                    "batch",
                    "--test",
                    test,
                    "--",
                    "--test-threads=1",
                ],
            )
        run.execute(
            "dory_benchmark",
            [
                *run.cargo,
                "test",
                "--release",
                *common,
                "-p",
                "parcomm-dory-bench",
                "--test",
                "dory_benchmark",
            ],
        )
        return
    if args.action == "build":
        run.execute("build", [*run.cargo, "build", "--release", *common, "--workspace"])
        return

    bench = "dory_e2e"
    if args.action == "smoke":
        options = ["homogeneous", "--matrix-count", "2", "--rows", "31", "--cols", "37"]
    elif args.bva:
        preset = f"llama{args.case.split('-')[0].lower()}-{args.model.dtype}"
        options = [preset, "--manifest", args.manifest.resolve(), "--bva", args.bva.resolve()]
    else:
        bench = "experiment_llama" + args.case.replace("-", "_")
        options = [
            "--input",
            args.input.resolve(),
            "--converter",
            CONVERTER,
            "--python",
            sys.executable,
        ]
    if args.threads != 64:
        options.append("--allow-non-64-threads")
    command = [*run.cargo, "bench", *common, "-p", "parcomm-dory-bench", "--bench", bench]
    run.execute("build", [*command, "--no-run"])
    # Keep GNU time and the benchmark output together in the legacy run.log.
    log = run.execute("run", ["/usr/bin/time", "-v", *command, "--", *options], merge_stderr=True)
    lines = set(log.read_text().splitlines())
    for marker in [
        "verified_marker=SECTION6_E2E_VERIFIED",
        "shape_validity_proof_status=verified",
        "decoded_proof_verified=true",
    ]:
        require(marker in lines, f"Missing {marker} in {log}")


def model_source(run, args):
    if args.bva:
        return args.description.resolve(), args.bva.resolve(), None
    options = [
        "--input",
        args.input.resolve(),
        "--model-family",
        args.model.family,
        "--storage-dtype",
        args.model.dtype,
    ]
    converter = [sys.executable, CONVERTER]
    description = run.execute(
        "describe", [*converter, "describe-json", *options], stdout=run.out / "description.json"
    )
    return description, "-", [*converter, "stream", *options]


def stream_checkpoint(run, command, converter, description, label):
    """Hash the converter's output as the native prover consumes it."""
    digest = hashlib.sha256()
    count = 0
    start = time.monotonic()
    print(f"Running {label}", flush=True)
    with (
        (run.out / f"{label}.log").open("xb") as log,
        (run.out / "stages.log").open("xb") as err,
        (run.out / "conversion.log").open("xb") as conversion_log,
        subprocess.Popen(
            run.record(command),
            cwd=ROOT,
            env=run.env,
            stdin=subprocess.PIPE,
            stdout=log,
            stderr=err,
        ) as prover,
        subprocess.Popen(
            run.record(converter),
            cwd=ROOT,
            env=run.env,
            stdout=subprocess.PIPE,
            stderr=conversion_log,
        ) as producer,
    ):
        with producer.stdout, prover.stdin:
            for block in iter(lambda: producer.stdout.read(8 << 20), b""):
                digest.update(block)
                count += len(block)
                prover.stdin.write(block)
        require(producer.wait() == 0, "Checkpoint conversion failed")
        require(prover.wait() == 0, "Native proving failed")
    require(count == read_json(description)["stream_bytes"], "Wrong checkpoint stream length")
    save_json(
        run.out / "input-audit.json",
        {
            "bytes": count,
            "sha256": digest.hexdigest(),
            "pipeline_wall_seconds": time.monotonic() - start,
        },
    )
    return run.out / f"{label}.log"


def run_native(run, args):
    """Legacy QAFold benchmark with public inputs and one native opening."""
    source = ROOT / "qafold" / args.model.field
    common = ["--release", "--locked", "--manifest-path", source / "Cargo.toml"]
    if args.action == "test":
        run.execute("tests", [*run.cargo, "test", *common])
        run.execute(
            "backend-tests",
            [
                *run.cargo,
                "test",
                "--release",
                "--locked",
                "--manifest-path",
                source / "vendor/qafold/Cargo.toml",
                "--features",
                "profile-encoding",
            ],
        )
        return

    name = "parcomm-qafold" if args.model.field == "f65521" else "parcomm-qafold-koalabear-8b"
    run.execute("build", [*run.cargo, "build", *common, "--bin", name])
    if args.action == "build":
        return
    binary = run.target / "release" / name
    bundle = run.out / "bundle"
    options = [
        "--output",
        bundle,
        "--threads",
        args.threads,
        "--interleave-log",
        args.interleave_log,
        "--cache-mode",
        "recompute",
    ]
    if args.action == "smoke":
        run.execute("run", [binary, "demo", *options, "--chunk-log", "10", "--packed-log", "4"])
    else:
        description, bva, converter = model_source(run, args)
        command = [
            "/usr/bin/time",
            "-v",
            "-o",
            run.out / "resources.log",
            binary,
            "prove",
            "--description",
            description,
            "--input",
            bva,
            *options,
            "--chunk-log",
            "30",
            "--packed-log",
            args.model.packed_log,
        ]
        if converter:
            stream_checkpoint(run, command, converter, description, "run")
        else:
            run.execute("run", command)
    run.execute("verify", [binary, "verify", "--output", bundle, "--threads", "1"], verifier=True)
    result = read_json(bundle / "result.json")
    verification = read_json(bundle / "verification.json")
    statement = read_json(bundle / "commitment.json")
    require(
        result["verified"] and verification["verified"] and result["cache_mode"] == "recompute",
        "Native verification failed",
    )
    require(
        verification["profile"]["native_openings"] == 1
        and verification["profile"]["authenticated_roots"] == len(statement["roots"]),
        "Unexpected native opening or root count",
    )
    if args.interleave_log:
        require(
            statement["version"] == 3
            and len(statement["roots"]) == 1
            and result["pcs_layout"] == "whole-matrix-interleaved"
            and result["prover_profile"]["terminal_batch_binding_seconds"] == 0,
            "Unexpected interleaved layout",
        )


def section6_model(run, args, native, private):
    description, bva, converter = model_source(run, args)
    desc = read_json(description)
    case = args.model
    require(
        desc["storage_dtype"] == case.dtype and desc["model_family"] == case.family,
        "Description does not match the selected model family or storage type",
    )
    require(
        desc["layout"]["logical_entries"] == 1 << (33 if args.case.startswith("8B") else 37),
        "Description does not match the selected model size",
    )
    if args.bva:
        require(bva.stat().st_size == desc["stream_bytes"], "BVA size differs from its description")

    key = args.case.lower().replace("-", "").removesuffix("bit")
    capacity = read_json(CAPACITIES)[key]
    config = {
        "chunk_log": 30,
        "interleave_log": 7,
        "packed_log": case.packed_log,
        "query_rf_bits": 100,
        "terminal_log": case.terminal_log,
        "merged_switches": 2,
    }
    save_json(run.out / "capacity.json", capacity)
    save_json(run.out / "config.json", config)
    command = run.with_resources(
        "native",
        [
            native,
            "prove",
            "--output",
            private,
            "--description",
            description,
            "--input",
            bva,
            "--hidden-capacity",
            run.out / "capacity.json",
            "--config",
            run.out / "config.json",
            "--aux-interleave-log",
            case.aux_log,
            "--native-tree-cache-mib",
            1024,
        ],
    )
    if converter:
        stream_checkpoint(run, command, converter, description, "native")
    else:
        run.execute("native", command)
    statement = read_json(private / "public.json")
    require(
        statement["capacity"] == capacity
        and statement["config"] == config
        and statement["aux_interleave_log"] == case.aux_log,
        "Native public statement differs from the selected model configuration",
    )


def run_section6(run, args):
    if args.action == "test":
        common = ["test", "--release", "--locked", "--manifest-path"]
        run.execute(
            "native-tests",
            [
                *run.cargo,
                *common,
                ROOT / "qafold" / args.model.field / "Cargo.toml",
                "--features",
                "section6",
                "--lib",
            ],
        )
        run.execute(
            "outer-tests",
            [
                *run.cargo,
                *common,
                ROOT / "benchmarks/qafold_zk/Cargo.toml",
                "--workspace",
                "--lib",
                "--",
                "--test-threads=1",
            ],
        )
        return

    width = args.model.dtype[1:]
    native = run.bench_binary(f"qa{width}-section6", f"qafold_section6_{width}bit")
    outer = run.bench_binary("qa-zk", "qafold_zk")
    if args.action == "build":
        return

    private = run.out / "private"
    if args.action == "smoke":
        run.execute("native", run.with_resources("native", [native, "demo", "--output", private]))
    else:
        section6_model(run, args, native, private)
    checked = run.execute("native-verify", [native, "verify", "--output", private], verifier=True)
    require(read_json(checked)["verified"] is True, "Private native verification failed")

    # Pin the benchmark's application records before creating either outer proof.
    # Real applications authenticate these two records through their own channel.
    application = run.out / "application"
    public = run.out / "public"
    application.mkdir()
    public.mkdir()
    for filename in ("prior.json", "expected.json"):
        shutil.copyfile(private / filename, application / filename)
    for filename in ("registration_public.json", "public.json"):
        shutil.copyfile(private / filename, public / filename)

    registration = public / "registration.bin"
    opening = public / "opening.bin"
    statement = public / "registration_public.json"
    for action, source, proof, backend in (
        ("register", statement, registration, REGISTRATION_BACKEND),
        ("prove", public / "public.json", opening, OPENING_BACKEND),
    ):
        command = run.with_resources(action, [outer, action, source, private, proof])
        result = read_json(run.execute(action, command))
        require(result["backend"] == backend, f"Expected {backend}, got {result['backend']}")
        require(
            result["verified"] is True
            and result["zk"] is True
            and result["proof_bytes"] == proof.stat().st_size,
            f"Invalid outer {action} result",
        )

    # The independent verifier receives neither the native bundle nor public.json.
    command = [
        outer,
        "verify-registered",
        application / "prior.json",
        statement,
        registration,
        application / "expected.json",
        opening,
    ]
    result = read_json(run.execute("verify", run.with_resources("verify", command), verifier=True))
    require(
        result["backend"] == OPENING_BACKEND
        and result["registration_verified"] is True
        and result["registration_verifications"] == 1
        and result["verified"] is True
        and result["zk"] is True
        and result["count"] == 1
        and result["openings"][0]["verified"] is True
        and result["openings"][0]["proof_bytes"] == opening.stat().st_size,
        "Registered opening verification failed",
    )


def main():
    args = parse_args()
    os.umask(0o077)
    try:
        run = Run(args)
    except FileExistsError:
        sys.exit(f"Output already exists. Choose a new directory for --output ({args.output}).")
    try:
        if args.dory:
            run_dory(run, args)
        elif args.backend == "qafold-zk":
            run_section6(run, args)
        else:
            run_native(run, args)
    except (subprocess.CalledProcessError, RuntimeError, OSError, ValueError, KeyError) as exc:
        sys.exit(f"{exc}\nSee the private logs in {run.out}")
    (run.out / "status.txt").write_text("success\n")
    print("SUCCESS:", run.out)


if __name__ == "__main__":
    main()
