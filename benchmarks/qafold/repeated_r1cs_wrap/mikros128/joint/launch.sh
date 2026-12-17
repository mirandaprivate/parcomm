#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
export PARCOMM_STREAM_MASK=1 PARCOMM_STREAM_CAP=1 PARCOMM_CUT_LOG=14
export PARCOMM_OUTER_TREE_CACHE_BYTES=268435456
exec python3 -B "$root/tree/benchmarks/qafold/repeated_r1cs_wrap/run_outer.py" \
    "$@" --bin "$root/model-joint" --outer-version 16
