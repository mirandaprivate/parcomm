#!/usr/bin/env bash
# All source rewrites are confined to a new disposable tree.
set -euo pipefail
umask 077
[[ $# == 1 ]] || { echo 'usage: bash prepare.sh NEW_TREE' >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
wrap=$(cd "$here/../.." && pwd)
export RUSTUP_TOOLCHAIN=1.97.1 CARGO_NET_OFFLINE=true
bash "$wrap/flock_cpu/m4/merged/prover/prepare_b3.sh" "$1"
cd "$1"
s=benchmarks/qafold/repeated_r1cs_wrap
for stage in . single implicit shift intmul karatsuba shared_query range_table offset_suffix stream_mask fast_commit packed_guard; do
    python3 -B "$here/../$stage/prepare.py" "$PWD"
done
cp "$here/../stream_mask/check_stream_mask.rs" "$s/tests/"
find binius/crates "$s" -type f ! -path '*/__pycache__/*' -print0 |
    LC_ALL=C sort -z | xargs -0 sha256sum >generated.sha256
sha256sum --quiet -c generated.sha256
