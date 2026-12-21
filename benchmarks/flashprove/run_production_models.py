#!/usr/bin/env python3
"""Run each requested standalone production-layout PCS case exactly once."""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from production_inputs import Checkpoint, model_layout, policy_for

CASES = [
    ("8B-8bit", "Llama-3.1-8B-W8A8", 8),
    ("8B-16bit", "Llama-3.1-8B-BF16", 16),
    ("70B-8bit", "Llama-3.1-70B-W8A8", 8),
    ("70B-16bit", "Llama-3.1-70B-BF16-community", 16),
]


def save(path, value):
    path.write_text(json.dumps(value, default=str, indent=2) + "\n")


def run_logged(command, path, env=None):
    with path.open("w") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "output", "scratch", "binary", "layout-binary"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=48)
    parser.add_argument("--case", action="append", choices=[case[0] for case in CASES])
    args = parser.parse_args()
    if not 1 <= args.threads <= 64:
        parser.error("--threads must be between 1 and 64")
    args.binary = args.binary.resolve()
    args.layout_binary = args.layout_binary.resolve()
    for path in (args.binary, args.layout_binary, Path("/usr/bin/time")):
        if not path.is_file():
            parser.error(f"Missing required file {path}")
    cases = [entry for entry in CASES if not args.case or entry[0] in args.case]
    for _, folder, _ in cases:
        if not (args.models / folder / "config.json").is_file():
            parser.error(f"Missing checkpoint configuration in {args.models / folder}")

    args.output.mkdir(parents=True, exist_ok=False)
    args.scratch.mkdir(parents=True, exist_ok=False)
    save(args.output / "configuration.json", vars(args))
    env = dict(
        os.environ, OMP_NUM_THREADS=str(args.threads), OMP_PROC_BIND="spread", OMP_PLACES="cores"
    )
    results = []
    for case, folder, bits in cases:
        target = args.output / case
        target.mkdir()
        model = args.models / folder
        layout = model_layout(Checkpoint(model), args.layout_binary)
        save(target / "layout.json", layout)
        policy = target / "policy.txt"
        policy.write_text(policy_for(layout))
        rows = str(layout["rows"])
        prefix = target / "result"
        matrix = args.scratch / (case + ".W")
        plan = [args.binary, "plan", policy, rows, prefix]
        # Conversion runs separately so its allocations do not inflate prover RSS.
        convert = [
            sys.executable,
            Path(__file__).with_name("production_inputs.py"),
            "--model",
            model,
            "--layout-binary",
            args.layout_binary,
            "--bits",
            str(bits),
            "--prefix",
            args.scratch / case,
        ]
        prove = [
            "/usr/bin/time",
            "-v",
            "-o",
            target / "resources.log",
            args.binary,
            "prove",
            policy,
            rows,
            prefix,
            matrix,
            str(args.threads),
            "22",
            "12",
        ]
        verify = [args.binary, "verify", policy, rows, prefix]
        save(target / "commands.json", [plan, convert, prove, verify])
        run_logged(plan, target / "plan.log", env)
        print("CONVERT", case, flush=True)
        run_logged(convert, target / "conversion.log")
        conversion = args.scratch / (case + ".conversion.json")
        (target / "conversion.json").write_bytes(conversion.read_bytes())

        print("PROVE", case, flush=True)
        start = time.monotonic()
        run_logged(prove, target / "prover.log", env)
        run_logged(verify, target / "verify.log", env)
        text = (target / "prover.log").read_text()
        fields = {k: float(v) for k, v in re.findall(r"(\w+)=([0-9.eE+\-]+)", text)}
        if fields.get("verified") != 1 or "verified=1" not in (target / "verify.log").read_text():
            raise RuntimeError("verification missing")
        result = dict(case=case, **fields, wall_including_setup_and_io=time.monotonic() - start)
        results.append(result)
        save(args.output / "summary.json", results)
        print("COMPLETE", json.dumps(result), flush=True)
        matrix.unlink()  # Only this run's generated matrix, after both verifications.
    print("ALL_REQUESTED_CASES_VERIFIED", flush=True)


if __name__ == "__main__":
    main()
