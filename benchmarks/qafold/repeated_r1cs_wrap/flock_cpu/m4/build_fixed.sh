#!/usr/bin/env bash
# Rebuild the measured v7 implementation in a new directory, with its fast paths on by default.
set -euo pipefail
umask 077
if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "usage: bash build_fixed.sh NEW_DIRECTORY [FLOCK_SOURCE_TAR_GZ]" >&2
    exit 2
fi
src=$(cd "$(dirname "$0")" && pwd)
archive=$(realpath -e -- "${2:-$src/../../build/flock-cpu-20261212-side/source.tar.gz}")
expected=d98feebaf7fb81159b59fd3e012c1a5003ff56297ce0ef9ae900e741b95948c1
[[ $(sha256sum < "$archive" | cut -d' ' -f1) == "$expected" ]] || {
    echo "Wrong Flock v7 source archive" >&2
    exit 1
}
(cd "$src" && sha256sum --quiet -c fixed.sha256)
export RUSTUP_TOOLCHAIN=${RUSTUP_TOOLCHAIN:-1.97.1}
rustc --version | grep -q '^rustc 1\.97\.1 ' || { echo "Expected Rust 1.97.1" >&2; exit 1; }
mkdir -- "$1"
cd -- "$1"
tar -xzf "$archive"
sha256sum --quiet -c manifest.sha256
patch --batch --fuzz=0 -p1 < "$src/m4.patch"
sha256sum --quiet -c "$src/m4manifest.sha256"
patch --batch --fuzz=0 -p1 < "$src/defaults.patch"
sha256sum --quiet -c "$src/defaults.sha256"
# Check the entire tree again after applying both patches. Last entry wins.
awk '{h[$2]=$1} END {for (f in h) print h[f] "  " f}' \
    manifest.sha256 "$src/m4manifest.sha256" "$src/defaults.sha256" | LC_ALL=C sort -k2 > fixed-source.sha256
echo 'c8504f4f61dae0b20926b93590b76f40e599263458cee3f513da9ec6d14e7810  fixed-source.sha256' | sha256sum --quiet -c -
sha256sum --quiet -c fixed-source.sha256
export CARGO_TARGET_DIR="$PWD/target"
export CARGO_NET_OFFLINE=true
unset CARGO_ENCODED_RUSTFLAGS
export RUSTFLAGS="-C target-cpu=native"
unset PARCOMM_GFNI PARCOMM_CUT_LOG PARCOMM_DIRECT_FRI PARCOMM_FUSE_NTT
unset PARCOMM_M4_LEVEL PARCOMM_BORROW_SCHEDULE PARCOMM_OUTER_TREE_CACHE_BYTES
opts=(--manifest-path benchmarks/qafold/repeated_r1cs_wrap/Cargo.toml
      --locked --offline --release --features outer-grouped-products)
cargo test "${opts[@]}" --test flock_cpu
cargo test "${opts[@]}" --lib -- outer_merkle additive_fri
# Integration tests can replace target/release/model_zk with a dev-feature build.
# Publish only the production binary after all tests have finished.
cargo build "${opts[@]}" --bin model_zk
sha256sum target/release/model_zk fixed-source.sha256 > fixed-build.sha256
printf 'Built and tested %s/target/release/model_zk\n' "$PWD"
