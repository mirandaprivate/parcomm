#!/usr/bin/env python3
"""Build CPU benchmarks, check generated inputs, or time the Packed EO reduction."""

import argparse
import json
import os
import struct
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WIDTHS = ("4", "8", "16", "32", "64", "128", "full")


class Run:
    """Keep the commands, environment overrides and logs of one invocation together."""

    def __init__(self, args):
        self.args = args
        self.output = args.output.resolve()
        self.target = args.target_dir.resolve()
        self.output.mkdir(parents=True, exist_ok=False)
        self.target.mkdir(parents=True, exist_ok=True)
        self.commands = []
        self.environment = dict(
            os.environ,
            RAYON_NUM_THREADS=str(args.threads),
            OMP_NUM_THREADS=str(args.threads),
            CARGO_TARGET_DIR=str(self.target),
        )
        # Do not inherit test inputs or kernel choices from earlier runs.
        for name in (
            "EO_TEST_PATTERN",
            "EO_EQ_PATTERN",
            "EO_CROSS_KERNEL",
            "EO_CROSS_SIMD",
            "EO_SMALL_LEAF",
        ):
            self.environment.pop(name, None)
        self.write_json("configuration.json", vars(args))

    def write_json(self, name, data):
        (self.output / name).write_text(
            json.dumps(data, default=str, indent=2) + "\n", encoding="utf-8"
        )

    def execute(self, label, command, *, cwd=ROOT, **settings):
        command = list(map(str, command))
        self.commands.append({"command": command, "cwd": str(cwd), "settings": settings})
        self.write_json("commands.json", self.commands)
        path = self.output / f"{label}.log"
        with path.open("w") as stream:
            try:
                subprocess.run(
                    command,
                    cwd=cwd,
                    env=self.environment | settings,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            except subprocess.CalledProcessError as exc:
                raise RuntimeError(
                    f"{label} exited with status {exc.returncode}, see {path}"
                ) from exc
        return path


def cargo_binary(run, command, name, cwd):
    """Use the executable from this Cargo invocation, even with a shared target directory."""
    command += ["--locked", "--message-format=json-render-diagnostics"]
    if run.args.offline:
        command.append("--offline")
    log = run.execute("build", command, cwd=cwd)
    binaries = []
    with log.open(encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("{"):
                item = json.loads(line)
                if (
                    item.get("reason") == "compiler-artifact"
                    and item["target"]["name"] == name
                    and item.get("executable")
                ):
                    binaries.append(item["executable"])
    if len(binaries) != 1:
        raise RuntimeError(f"expected one {name} executable in {log}, found {len(binaries)}")
    return binaries[0]


def check_packed_eo(log, smoke):
    lines = log.read_text(encoding="utf-8").splitlines()
    if "accepted=true" not in lines:
        raise RuntimeError(f"missing Packed EO acceptance marker in {log}")
    if smoke:
        checks = (
            "endpoint_audit",
            "tamper_rejected",
            "full_field_equivalence_checked",
            "explicit_eq_claim_checked",
            "altered_point_rejected",
        )
        tokens = set(" ".join(lines).split())
        for check in checks:
            if f"{check}=true" not in tokens:
                raise RuntimeError(f"missing {check} confirmation in {log}")


def packed_eo(run):
    name = "packed_eo_bitwidth"
    cargo = ["cargo", "+nightly-2026-03-21"]
    mirror = ROOT / ".cargo/jolt-vendor-config.toml"
    if mirror.is_file() and (ROOT / "dependencies-jolt").is_dir():
        cargo += ["--config", mirror]
    cargo += ["bench", "--no-run", "-p", "parcomm-dory-bench", "--bench", name]
    binary = cargo_binary(run, cargo, name, ROOT)
    if run.args.action == "build":
        return

    for width in WIDTHS:
        if run.args.action == "smoke":
            for pattern in ("mixed", "min", "max"):
                log = run.execute(
                    f"{width}-{pattern}",
                    [binary, width, "16", "--smoke"],
                    EO_TEST_PATTERN=pattern,
                )
                check_packed_eo(log, smoke=True)
            for point in ("zero", "one", "alternating"):
                log = run.execute(
                    f"{width}-point-{point}",
                    [binary, width, "8", "--smoke"],
                    EO_EQ_PATTERN=point,
                )
                check_packed_eo(log, smoke=True)
        else:
            resources = run.output / f"{width}-resources.log"
            log = run.execute(
                width,
                ["/usr/bin/time", "-v", "-o", resources, binary, width, run.args.log_n],
            )
            check_packed_eo(log, smoke=False)
        print(f"Packed EO {width} passed", flush=True)


def check_verification(log, field):
    for line in reversed(log.read_text(encoding="utf-8").splitlines()):
        if line.startswith("{"):
            if json.loads(line).get(field) is True:
                return
            break
    raise RuntimeError(f"expected {field}=true in {log}")


def hyrax(run):
    base = HERE / "hyrax"
    binary = cargo_binary(run, ["cargo", "+1.95", "build", "--release"], "hyrax-model-bench", base)
    if run.args.action == "build":
        return

    description = base / "batch-smoke-description.json"
    entries = json.loads(description.read_text(encoding="utf-8"))["stream_entries"]
    for width, fmt in ((1, "<b"), (2, "<h")):
        data = run.output / f"input-{width}.bin"
        data.write_bytes(b"".join(struct.pack(fmt, index % 101 - 50) for index in range(entries)))
        result = run.output / f"case-{width}"
        run.execute(
            f"{width}-prove",
            [binary, data, width, description, result, run.args.threads],
        )
        log = run.execute(
            f"{width}-verify",
            [binary, "verify", result, "negative"],
            RAYON_NUM_THREADS="1",
        )
        check_verification(log, "verified_hidden_evaluation")
        print(f"Hyrax {width * 8}-bit passed", flush=True)


def flashprove(run):
    base = HERE / "flashprove"
    for name in ("equivalence_test", "native_test", "model_bench"):
        flags = ["-std=c++17", "-O3", "-fopenmp", "-DBLK_FIELD=2", "-DBLK_HASH=1"]
        if name != "equivalence_test":
            flags.append("-DSERVING_BUILD")
        run.execute(
            f"build-{name}",
            [
                run.args.cxx,
                *flags,
                "-I",
                base / "upstream/blocks",
                "-I",
                base / "cpu",
                base / f"cpu/{name}.cpp",
                "-o",
                run.target / name,
            ],
        )
    if run.args.action == "build":
        return

    run.execute("equivalence", [run.target / "equivalence_test"])
    run.execute("native", [run.target / "native_test"])
    data = run.output / "input.bin"
    data.write_bytes(bytes(index % 251 for index in range(1024)))
    prefix = run.output / "model"
    binary = run.target / "model_bench"
    run.execute("model", [binary, data, 1, run.args.threads, prefix, 11])
    log = run.execute("independent-verify", [binary, "verify", prefix], OMP_NUM_THREADS="1")
    check_verification(log, "verified")


def main():
    backends = {"packed_eo": packed_eo, "flashprove": flashprove, "hyrax": hyrax}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=backends)
    parser.add_argument(
        "action",
        choices=("build", "smoke", "bench"),
        help="bench is available only for packed_eo",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New directory for logs and outputs"
    )
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=ROOT / "target/benchmarks",
        help="Reusable build directory",
    )
    parser.add_argument(
        "--cxx", default=os.environ.get("CXX", "g++"), help="FlashProve C++ compiler"
    )
    parser.add_argument("--threads", type=int, default=2, help="Prover threads (default 2)")
    parser.add_argument("--offline", action="store_true", help="Pass --offline to Cargo")
    parser.add_argument(
        "--log-n",
        type=int,
        default=30,
        help="Packed EO bench log2 length (8 to 30, default 30)",
    )
    args = parser.parse_args()
    if args.threads < 1 or (args.backend == "flashprove" and args.threads > 64):
        parser.error("--threads must be positive and at most 64 for FlashProve")
    if args.action == "bench":
        if args.backend != "packed_eo":
            parser.error("bench requires packed_eo. See benchmarks/README.md for model runners.")
        if not 8 <= args.log_n <= 30:
            parser.error("--log-n must be between 8 and 30")
    try:
        run = Run(args)
        backends[args.backend](run)
        (run.output / "status.txt").write_text("success\n", encoding="utf-8")
        print(f"Success. Logs saved in {run.output}")
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
