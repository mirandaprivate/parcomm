#!/usr/bin/env bash
# Apply to a disposable prepared tree only. Keep the measured manifest immutable.
set -euo pipefail
umask 077
[[ $# == 1 ]] || { echo "usage: bash build.sh FRESH_PREPARED_TREE" >&2; exit 2; }
src=$(cd "$(dirname "$0")" && pwd)
cd -- "$1"
sub=benchmarks/qafold/repeated_r1cs_wrap
[[ -f "$sub/Cargo.toml" && -d binius && ! -e .git && ! -e prover-reference ]]
if [[ -e merged-source.sha256 ]]; then
    echo "5fcb46f0881554080fc0be61d8fc10c15e1ea8488ad0bf072bb3d5719d06aadd  merged-source.sha256" | sha256sum --quiet -c -
    manifest=merged-source.sha256
elif [[ -f b3-v7-source.sha256 ]]; then
    manifest=b3-v7-source.sha256
else
    manifest=manifest.sha256
fi
sha256sum --quiet -c "$manifest"
files=(binius/crates/iop-prover/src/{fri/fold,basefold/index_rounds}.rs)
sha256sum --quiet -c "$src/before.sha256"
patch --dry-run --batch --forward --fuzz=0 -p1 < "$src/prover.patch"
export RUSTUP_TOOLCHAIN=${RUSTUP_TOOLCHAIN:-1.97.1}
rustc --version | grep -q '^rustc 1\.97\.1 '
export CARGO_NET_OFFLINE=true CARGO_TARGET_DIR="$PWD/target"
unset CARGO_ENCODED_RUSTFLAGS
export RUSTFLAGS="-C target-cpu=native"
unset PARCOMM_GFNI PARCOMM_CUT_LOG PARCOMM_DIRECT_FRI PARCOMM_FUSE_NTT
unset PARCOMM_M4_LEVEL PARCOMM_BORROW_SCHEDULE PARCOMM_OUTER_TREE_CACHE_BYTES
opts=(--manifest-path "$sub/Cargo.toml" --locked --offline --release --features outer-grouped-products)
cargo build "${opts[@]}" --bin model_zk
mkdir prover-reference
cp --parents "${files[@]}" prover-reference/
cp target/release/model_zk prover-reference/model_zk
patch --batch --forward --fuzz=0 -p1 < "$src/prover.patch"
sha256sum --quiet -c "$src/after.sha256"
python3 -B "$src/make_test.py" prover-reference .
cargo test "${opts[@]}" --test compare_folds
cargo test "${opts[@]}" --test flock_cpu
cargo test "${opts[@]}" --lib -- outer_merkle additive_fri
cargo test "${opts[@]}" --bin model_zk -- extension_plan
cargo build "${opts[@]}" --bin model_zk
# Preserve a complete manifest for this variant without changing the upstream one.
grep -Fv -e "  ${files[0]}" -e "  ${files[1]}" "$manifest" > prover-source.sha256
sha256sum "${files[@]}" "$sub/tests/compare_folds.rs" >> prover-source.sha256
sha256sum --quiet -c prover-source.sha256
sha256sum prover-source.sha256 prover-reference/model_zk target/release/model_zk
