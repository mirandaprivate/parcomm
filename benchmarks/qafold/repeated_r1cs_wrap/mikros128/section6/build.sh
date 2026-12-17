#!/usr/bin/env bash
# Isolate the existing v16 patches, then add the Section 6 sibling to the copy.
set -euo pipefail
umask 077
[[ $# == 1 ]] || { echo "usage: bash build.sh NEW_BUILD_DIR" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
mkdir -- "$1"
work=$(cd "$1" && pwd)
cd "$here/../../../../.."
s=benchmarks/qafold/repeated_r1cs_wrap
m=$s/mikros128
export RUSTUP_TOOLCHAIN=1.97.1 CARGO_NET_OFFLINE=true
export RUSTFLAGS="${RUSTFLAGS:--Ctarget-cpu=native}" CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"
bash "$m/fast_commit/prepare.sh" "$work/tree"
for stage in stream_cap joint section6; do
    python3 -B "$m/$stage/prepare.py" "$work/tree"
done
(
    cd "$work/tree"
    CARGO_TARGET_DIR="$work/outer" cargo build --manifest-path "$s/Cargo.toml" \
        --locked --offline --release --features outer-section6 --bin section6-zk
)
for field in f65521 koalabear; do
    CARGO_TARGET_DIR="$work/$field" cargo build --manifest-path "qafold/$field/Cargo.toml" \
        --locked --offline --release --features section6 --example section6
done
printf 'Ready in %s\n' "$work"
