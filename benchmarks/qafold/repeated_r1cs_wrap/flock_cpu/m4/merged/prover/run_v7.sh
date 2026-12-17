#!/usr/bin/env bash
# Delegate all statement, input, geometry and validation options to run_outer.py.
set -euo pipefail
umask 077
(( $# )) || { echo "usage: bash run_v7.sh PREPARED_TREE [run_outer.py options]" >&2; exit 2; }
tree=$(cd -- "$1" && pwd)
shift
[[ -f "$tree/prover-source.sha256" && ( -f "$tree/b3-v7-source.sha256" || -f "$tree/merged-source.sha256" ) ]] ||
    { echo "Use the complete merged v7 build." >&2; exit 2; }
# Keep the M4 defaults. The folding candidate remains available via --bin.
export PARCOMM_CUT_LOG=${PARCOMM_CUT_LOG:-12}
export PARCOMM_OUTER_TREE_CACHE_BYTES=${PARCOMM_OUTER_TREE_CACHE_BYTES:-268435456}
here=$(cd -- "$(dirname "$0")" && pwd)
exec python3 -B "$here/switch_policy.py" "$tree/benchmarks/qafold/repeated_r1cs_wrap" \
    --bin "$tree/prover-reference/model_zk" --outer-version 7 "$@"
