#!/usr/bin/env bash
# Linux / WSL. The two native prover executables are separate inputs to check_merged.py.
set -euo pipefail
umask 077
[[ $# == 1 ]] || { echo "usage: bash build.sh PREPARED_TREE" >&2; exit 2; }
cd -- "$1"
echo "5fcb46f0881554080fc0be61d8fc10c15e1ea8488ad0bf072bb3d5719d06aadd  merged-source.sha256" | sha256sum --quiet -c -
sha256sum --quiet -c merged-source.sha256
export RUSTUP_TOOLCHAIN=${RUSTUP_TOOLCHAIN:-1.97.1}
rustc --version | grep -q '^rustc 1\.97\.1 ' || { echo "Expected Rust 1.97.1" >&2; exit 1; }
export CARGO_NET_OFFLINE=true CARGO_TARGET_DIR="$PWD/target"
unset CARGO_ENCODED_RUSTFLAGS
export RUSTFLAGS="-C target-cpu=native"
unset PARCOMM_GFNI PARCOMM_CUT_LOG PARCOMM_DIRECT_FRI PARCOMM_FUSE_NTT
unset PARCOMM_M4_LEVEL PARCOMM_BORROW_SCHEDULE PARCOMM_OUTER_TREE_CACHE_BYTES
opts=(--manifest-path benchmarks/qafold/repeated_r1cs_wrap/Cargo.toml
      --locked --offline --release --features outer-grouped-products)
cargo test "${opts[@]}" --test flock_cpu
cargo test "${opts[@]}" --lib -- outer_merkle additive_fri
cargo test "${opts[@]}" --bin model_zk -- extension_plan
# Rust integration tests may build a dev-feature binary, so rebuild for release last.
cargo build "${opts[@]}" --bin model_zk
sha256sum target/release/model_zk merged-source.sha256 > merged-build.sha256

