#!/usr/bin/env python3
"""Measure one salted top-row membership proof for each requested archive.

Private rows and salts stay in a temporary directory. The retained files
suffice for independent verification of this component. Keep the generated
benchmark statement distinct from commitments published before sampling.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
CASES = {"8b8": (482, 24), "8b16": (491, 25), "70b8": (502, 28), "70b16": (513, 29)}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(work, exe, command, args, threads):
    name = command.split("-")[0]
    resources = work / (name + ".time")
    cmd = ["/usr/bin/time", "-v", "-o", str(resources), str(exe), command, *map(str, args)]
    env = dict(os.environ, RAYON_NUM_THREADS=str(threads), LC_ALL="C")
    with (work / (name + ".log")).open("x") as out:
        subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, env=env, check=True)
    log = (work / (name + ".log")).read_text()
    stats = dict(line.split("=", 1) for line in log.splitlines() if "=" in line)
    times = dict(line.strip().split(": ", 1) for line in resources.read_text().splitlines()
                 if ": " in line)
    assert times["Exit status"] == "0"
    stats["peak_rss_kib"] = int(times["Maximum resident set size (kbytes)"])
    return stats


def reject_changes(exe, directory, public, proof):
    """Test the independent verifier, including ordered coverage and EOF."""
    items = json.loads(public.read_bytes())
    encoded = proof.read_bytes()
    successful = []
    for case in ("commitment", "index", "depth", "order", "omission", "proof", "trailing"):
        changed = copy.deepcopy(items)
        data = encoded
        if case == "commitment":
            changed[0]["commitment"][0] ^= 1
        elif case == "index":
            changed[0]["index"] ^= 1
        elif case == "depth":
            changed[0]["depth"] += 1
        elif case == "order":
            changed.reverse()
        elif case == "omission":
            changed.pop()
        elif case == "proof":
            data = bytes([encoded[0] ^ 1]) + encoded[1:]
        else:
            data += b"\x00"
        bad_public = directory / "changed.json"
        bad_proof = directory / "changed.bin"
        bad_public.write_text(json.dumps(changed))
        bad_proof.write_bytes(data)
        result = subprocess.run([exe, "verify-paths", bad_public, bad_proof],
                                env=dict(os.environ, RAYON_NUM_THREADS="1"),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if result.returncode != 1 or "Error:" not in result.stdout or "verified=true" in result.stdout:
            raise RuntimeError(f"failed to reject {case} cleanly: {result.stdout}")
        successful.append(case)
    return successful


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--model", choices=CASES, help="default runs each bundle once")
    args = parser.parse_args()
    exe = args.bin.resolve(strict=True)
    if not 1 <= args.threads <= 1024:
        parser.error("invalid thread count")
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    sources = [HERE / name for name in ("Cargo.toml", "Cargo.lock", "export_paths.py",
                                       "run_path_wrap.py")] + sorted((HERE / "src").glob("*.rs"))
    meta = dict(binary_sha256=sha(exe), source_sha256={str(p.relative_to(HERE)): sha(p) for p in sources},
                threads=args.threads, verifier_threads=1, rustflags=os.environ.get("RUSTFLAGS"),
                scope="QAFold top-row membership only. Offline sampling and retrospective salts.")
    (root / "setup.json").write_text(json.dumps(meta, indent=2))
    for case in ([args.model] if args.model else CASES):
        work = root / case
        work.mkdir()
        public = work / "public.json"
        proof = work / "path.proof"
        print(f"{case} starting", flush=True)
        with tempfile.TemporaryDirectory(prefix="qafold-path-") as temp:
            private = Path(temp) / "private.json"
            with (work / "extract.log").open("x") as out:
                subprocess.run([sys.executable, "-B", HERE / "export_paths.py", "--all-paths",
                                "--model", case, "--salted", "--public", public, "--private", private],
                               stdout=out, stderr=subprocess.STDOUT, check=True)
            paths = json.loads(public.read_bytes())
            count, depth = CASES[case]
            assert len(paths) == count == len({p["index"] for p in paths})
            assert len({bytes(p["commitment"]) for p in paths}) == 1
            assert all(p["depth"] == depth and set(p) == {"index", "depth", "commitment"} for p in paths)
            p = measure(work, exe, "prove-paths", [public, private, proof], args.threads)
            assert p["self_verified"] == "true" and int(p["paths"]) == count
            assert int(p["proof_bytes"]) == proof.stat().st_size and p["salted"] == "true"
            # Regression check for accidental inclusion of cleartext material.
            raw = proof.read_bytes()
            for row in json.loads(private.read_bytes()):
                for field in ("root", "salt", "row"):
                    assert bytes(row[field]) not in raw
            private.unlink()
            v = measure(work, exe, "verify-paths", [public, proof], 1)
            assert v["verified"] == "true" and int(v["paths"]) == count and v["salted"] == "true"
            result = dict(model=case, prover=p, verifier=v, proof_sha256=sha(proof),
                          statement_sha256=sha(public))
            print(case, p["prover_s"], p["proof_bytes"], v["independent_verifier_s"],
                  p["peak_rss_kib"], flush=True)
            result["rejected"] = reject_changes(exe, Path(temp), public, proof)
            (work / "result.json").write_text(json.dumps(result, indent=2))
    print("ALL_REQUESTED_PATH_BATCHES_VERIFIED")


if __name__ == "__main__":
    main()
