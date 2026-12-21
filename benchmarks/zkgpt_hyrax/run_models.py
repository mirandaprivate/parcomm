#!/usr/bin/env python3
"""Run the zkGPT PCS adapter on the same compact inputs as the Hyrax baseline."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def dump(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def layout(description, width):
    tensors = description["tensors"]
    buckets = [[] for _ in tensors]
    offset = 0
    for b in description["buckets"]:
        buckets[b["tensor_index"]].append(
            [
                offset,
                b["row_offset"],
                b["col_offset"],
                b["physical_row_len"],
                b["physical_col_len"],
                b["col_len"],
            ]
        )
        offset += b["entry_count"]
    assert offset == description["stream_entries"]
    lines = [f"ZKGPT_HYRAX_PLAN_V1 {width} {offset} {len(tensors)}"]
    for index, t in enumerate(tensors):
        assert index == t["index"]
        rows, cols = t["matrix_shape"]
        assert rows * cols == t["element_count"]
        n = max(2, (rows * cols - 1).bit_length())
        n += n % 2
        assert n <= 30
        assert sum(b[3] * b[4] for b in buckets[index]) == rows * cols
        lines.append(f"{rows} {cols} {n} {len(buckets[index])}")
        lines.extend(" ".join(map(str, b)) for b in buckets[index])
    return "\n".join(lines) + "\n"


def host():
    mem = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    return dict(
        utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        load=os.getloadavg(),
        available_gib=int(mem["MemAvailable"].split()[0]) / 2**20,
        competing_processes=subprocess.getoutput(
            "ps -eo pid,pcpu,rss,comm --sort=-pcpu | head -12"
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["models", "output", "scratch", "binary"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--converter", type=Path, default=ROOT / "preprocessing/modelconvert.py")
    p.add_argument("--cases", type=Path, default=ROOT / "benchmarks/hyrax/cases.json")
    p.add_argument("--threads", type=int, default=48)
    a = p.parse_args()
    if not __debug__:
        p.error("Run without Python optimization so input and proof checks are enabled")
    if not 1 <= a.threads <= 256:
        p.error("--threads must be between 1 and 256")
    a.binary = a.binary.resolve()
    for path in (a.binary, a.converter, a.cases, Path("/usr/bin/time")):
        if not path.is_file():
            p.error(f"Missing required file {path}")
    cases = json.loads(a.cases.read_text())
    if not cases:
        p.error("The cases file is empty")
    for model, *_ in cases.values():
        if not (a.models / model).is_dir():
            p.error(f"Missing checkpoint directory {a.models / model}")
    os.environ["LC_ALL"] = "C"
    a.output.mkdir(parents=True, exist_ok=False)
    a.scratch.mkdir(parents=True, exist_ok=True)
    dump(a.output / "configuration.json", {k: str(v) for k, v in vars(a).items()})
    dump(a.output / "executables-sha256.json", {str(x): sha(x) for x in [a.binary, a.converter]})
    history, summaries = [], []

    def record(cmd):
        history.append(list(map(str, cmd)))
        dump(a.output / "commands.json", history)

    def progress(phase, scenario=None):
        state = dict(phase=phase, scenario=scenario, host=host())
        dump(a.output / "progress.json", state)
        print(json.dumps(state), flush=True)

    for name, (model, family, dtype, count, expected) in cases.items():
        out = a.output / name
        out.mkdir()
        pcs = out / "pcs"
        pcs.mkdir()
        width = 1 if dtype == "i8" else 2
        raw = a.scratch / (name + ".input")
        assert not raw.exists(), "Do not silently reuse or overwrite a previous input"
        base = [
            "--input",
            str(a.models / model),
            "--model-family",
            family,
            "--storage-dtype",
            dtype,
        ]
        cmd = [sys.executable, str(a.converter), "describe-json"] + base
        record(cmd)
        desc = json.loads(subprocess.check_output(cmd))
        assert desc["stream_entries"] == count
        dump(out / "description.json", desc)
        plan = out / "layout.tbl"
        plan.write_text(layout(desc, width))
        progress("converting", name)
        cmd = [sys.executable, str(a.converter), "stream"] + base
        record(cmd)
        h, size, start = hashlib.sha256(), 0, time.monotonic()
        with raw.open("xb") as dest, (out / "conversion.log").open("w") as err:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err)
            try:
                while chunk := proc.stdout.read(8 << 20):
                    dest.write(chunk)
                    h.update(chunk)
                    size += len(chunk)
                assert proc.wait() == 0, "conversion failed"
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
        dump(
            out / "input.json",
            dict(
                bytes=size,
                sha256=h.hexdigest(),
                expected_sha256=expected,
                conversion_seconds=time.monotonic() - start,
            ),
        )
        assert size == count * width and h.hexdigest() == expected, "input mismatch"
        progress("proving", name)
        before = host()
        cmd = [
            "/usr/bin/time",
            "-v",
            "-o",
            str(out / "resources.log"),
            str(a.binary),
            "prove",
            str(raw),
            str(plan),
            str(pcs),
            str(a.threads),
        ]
        record(cmd)
        start = time.monotonic()
        with (out / "run.log").open("w") as log, (out / "prover-progress.log").open("w") as err:
            subprocess.run(cmd, stdout=log, stderr=err, check=True)
        wall = time.monotonic() - start
        after = host()
        progress("verifying", name)
        cmd = [
            "/usr/bin/time",
            "-v",
            "-o",
            str(out / "verify-resources.log"),
            str(a.binary),
            "verify",
            str(pcs),
            "1",
        ]
        record(cmd)
        with (
            (out / "independent-verify.json").open("w") as log,
            (out / "verify.log").open("w") as err,
        ):
            subprocess.run(cmd, stdout=log, stderr=err, check=True)
        verification = json.loads((out / "independent-verify.json").read_text())
        assert verification["verified"]
        summary = json.loads((pcs / "summary.json").read_text())
        assert summary["verified_in_process"] and summary["group_count"] == 5
        assert summary["matrix_count"] == (291 if name.startswith("8B") else 723)
        assert summary["threads"] == a.threads
        artifacts = {f.name: sha(f) for f in sorted(pcs.iterdir()) if f.is_file()}
        summary.update(
            scenario=name,
            runs=1,
            input_sha256=expected,
            independent_verification=verification,
            artifact_sha256=artifacts,
            pipeline_wall_seconds=wall,
            host_before=before,
            host_after=after,
            scope="zkGPT Hyrax extraction; homomorphic size groups; public evaluation; PCS only",
        )
        dump(out / "summary.json", summary)
        summaries.append(summary)
        dump(a.output / "summary.json", summaries)
        print(name, "COMPLETE", json.dumps(summary), flush=True)
        raw.unlink()  # Only this runner's generated scratch input, after verification.
    progress("complete")
    print("ALL_REQUESTED_CASES_VERIFIED", flush=True)


if __name__ == "__main__":
    main()
