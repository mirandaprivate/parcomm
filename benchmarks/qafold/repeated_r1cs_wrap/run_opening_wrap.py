#!/usr/bin/env python3
"""Benchmark full, batched, single-level QAFold openings with prior commitments."""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import tempfile
from run_path_wrap import HERE, measure, sha


def negative_cases(exe, prior, claims, proof):
    original = json.loads(claims.read_bytes())
    digests = json.loads(prior.read_bytes())
    encoded = proof.read_bytes()
    outcomes = []
    with tempfile.TemporaryDirectory(prefix="zk-opening-negative-") as folder:
        files = [Path(folder) / f for f in ("prior", "claims", "proof")]
        for case in ("commitment", "point", "value", "order", "omission", "proof", "trailing"):
            changed = copy.deepcopy(original)
            expected = copy.deepcopy(digests)
            data = encoded
            if case == "commitment":
                expected["digests"][0][0] ^= 1
            elif case == "point":
                changed[0]["point"][0][0] ^= 1
            elif case == "value":
                changed[-1]["value"][0] ^= 1
            elif case == "order":
                changed.reverse()
            elif case == "omission":
                changed.pop()
            elif case == "proof":
                data = bytes([encoded[0] ^ 1]) + encoded[1:]
            else:
                data += b"\x00"
            files[0].write_text(json.dumps(expected))
            files[1].write_text(json.dumps(changed))
            files[2].write_bytes(data)
            proc = subprocess.run([exe, "verify", *files], env=dict(os.environ, RAYON_NUM_THREADS="1"),
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if proc.returncode != 1 or "Error:" not in proc.stdout or "verified=true" in proc.stdout:
                raise RuntimeError(f"unexpected verifier response for {case}: {proc.stdout}")
            outcomes.append(case)
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, choices=[2, 4, 8, 16], default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--field", choices=["f65521-ext8", "koalabear-ext4"])
    opts = parser.parse_args()
    exe = opts.bin.resolve(strict=True)
    dest = opts.out.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    sources = [HERE / f for f in ("Cargo.lock", "Cargo.toml", "run_opening_wrap.py", "run_path_wrap.py")]
    sources.extend(sorted((HERE / "src").glob("*.rs")))
    sources.extend(HERE / "opening_gadgets" / f for f in ("lib.rs", "Cargo.toml"))
    sibling = HERE.parent / "binary_wrap"
    sources.extend(sibling / "src" / (f + ".rs") for f in
                   ("circuit", "field", "hash_batch", "hashes", "pcs_algebra", "transcript"))
    for crate in [sibling / "fixtures", HERE.parents[2] / "qafold/koalabear/vendor/qafold"]:
        sources.append(crate / "Cargo.toml")
        sources.extend(sorted((crate / "src").rglob("*.rs")))
    metadata = dict(threads=opts.threads, verifier_threads=1, count=opts.count,
                    rustflags=os.getenv("RUSTFLAGS"), binary_sha256=sha(exe),
                    source_sha256={str(p.relative_to(HERE.parents[2])): sha(p) for p in sources})
    (dest / "setup.json").write_text(json.dumps(metadata, indent=2))
    for field in ([opts.field] if opts.field else ["f65521-ext8", "koalabear-ext4"]):
        print(field, "starting", flush=True)
        work = dest / field
        work.mkdir()
        prior = work / "prior.json"
        output = work / "public"
        claims = output / "evaluations.json"
        proof = output / "proof.bin"
        with tempfile.TemporaryDirectory(prefix="qafold-zk-") as tmp:
            commit = measure(work, exe, "commit", [field, opts.count, tmp, prior], opts.threads)
            before = sha(prior)
            prove = measure(work, exe, "prove", [prior, tmp, output], opts.threads)
            if (prove["self_verified"] != "true" or prove["field"] != field or
                    int(prove["proof_bytes"]) != proof.stat().st_size or
                    int(prove["openings"]) != opts.count or sha(prior) != before):
                raise ValueError("prover output mismatch")
        verify = measure(work, exe, "verify", [prior, claims, proof], 1)
        if verify["verified"] != "true" or verify["field"] != field:
            raise ValueError("verification failed")
        print(field, prove["prover_s"], prove["proof_bytes"], verify["independent_verifier_s"],
              prove["peak_rss_kib"], flush=True)
        record = dict(commit=commit, prover=prove, verifier=verify, prior_sha256=before,
                      claims_sha256=sha(claims), proof_sha256=sha(proof),
                      rejected=negative_cases(exe, prior, claims, proof))
        (work / "result.json").write_text(json.dumps(record, indent=2))
    print("ALL_REQUESTED_OPENING_BATCHES_VERIFIED")


if __name__ == "__main__":
    main()
