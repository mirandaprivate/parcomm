#!/usr/bin/env python3
"""Profile the v10 implicit and shift implementations against the same hidden opening."""
import argparse
import os
from pathlib import Path
import resource
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# implicit.report imports its workload checks from the comparison entry point.
from implicit.compare import (BACKEND, NEGATIVES, OPERATIONS, PROFILES, REL, WIRE, check,
                              check_other_binary, measure_field, public_files, workload)

VARIANTS = ("implicit", "prefix")
POLICIES = ("stream", "prefix")
INTMUL = ("prefix", "intmul")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("tree", "native", "first", "second", "output"):
        parser.add_argument(name, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--policies", action="store_true", help="compare stream and prefix builds")
    mode.add_argument("--intmul", action="store_true", help="compare prefix and optimized IntMul builds")
    parser.add_argument("--sampled", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit-gib", type=int, default=24)
    args = parser.parse_args()
    check(args.threads > 0 and args.limit_gib >= 0, "invalid resource limits")
    os.umask(0o077)
    sys.path.insert(0, str(args.tree.resolve(strict=True) / REL))
    import run_outer as runner
    from run_collection_wrap import save

    check(runner.BACKENDS[WIRE] == BACKEND, "expected the single-packed runner")
    if args.limit_gib:
        _, hard = resource.getrlimit(resource.RLIMIT_AS)
        resource.setrlimit(resource.RLIMIT_AS, (args.limit_gib << 30, hard))
    for key in list(os.environ):
        if key.startswith("PARCOMM_"):
            del os.environ[key]
    os.environ.update(PARCOMM_OUTER_TREE_CACHE_BYTES=str(256 << 20),
                      PARCOMM_OUTER_CHIP_PROFILE="1", RAYON_NUM_THREADS="1", LC_ALL="C")

    variants = INTMUL if args.intmul else POLICIES if args.policies else VARIANTS
    bins = dict(zip(variants, (args.first.resolve(strict=True), args.second.resolve(strict=True))))
    hashes = {name: runner.proof_hash(path) for name, path in bins.items()}
    check(len(set(hashes.values())) == 2, "expected distinct executables")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    save(out / "binaries.json", hashes)

    # The shared v10 fixture calls its native preparation executable "single".
    # Only the two variants in order enter the timing loops.
    records = {}
    for i, field in enumerate(runner.FIELDS):
        order = variants if i % 2 == 0 else variants[::-1]
        records[field] = measure_field(args, runner, field, dict(bins, single=bins[variants[0]]),
                                       out, order)
    for field, pair in records.items():
        for variant, other in zip(variants, reversed(variants)):
            name = f"{field}-{variant}"
            print("Cross-checking", name, "with", other, flush=True)
            sha = pair[variant]["sha256"]
            check_other_binary(runner, bins[other], out / name, sha)
            save(out / f"{name}-cross.json", dict(verifier=other, sha256=sha, verified=True,
                                                 rejected=NEGATIVES))
    check(all(runner.proof_hash(path) == hashes[name] for name, path in bins.items()),
          "binary changed during comparison")


if __name__ == "__main__":
    main()
