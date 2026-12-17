#!/usr/bin/env bash
# Use a new path on the Linux filesystem. The tree contains public synthetic data only.
set -euo pipefail
umask 077
if [[ $# != 2 ]]; then
    echo "usage: bash run.sh NATIVE_BIN_DIR NEW_DIRECTORY" >&2
    exit 2
fi
native=$(realpath -e "$1")
for exe in parcomm-qafold parcomm-qafold-koalabear-8b; do test -x "$native/$exe"; done
src=$(cd "$(dirname "$0")" && pwd)
wrap=$(cd "$src/../.." && pwd)
export RUSTUP_TOOLCHAIN=1.97.1 RUSTFLAGS="-C target-cpu=native" CARGO_NET_OFFLINE=true
export RAYON_NUM_THREADS=4
python3 -B -c 'import blake3'
mkdir -- "$2"
work=$(cd "$2" && pwd)
export CARGO_TARGET_DIR="$work/target"
s=benchmarks/qafold/repeated_r1cs_wrap
bash "$wrap/flock_cpu/m4/merged/prover/prepare_b3.sh" "$work/tree" >"$work/prepare.log" 2>&1
cd "$work/tree"
python3 -B "$src/../prepare.py" "$work/tree" >>"$work/prepare.log"
build_variant() {
    cargo build --manifest-path "$s/Cargo.toml" --locked --offline --release --features "$2" --bin model_zk
    cp "$CARGO_TARGET_DIR/release/model_zk" "$work/v$1"
}
build_variant 7 outer-grouped-products
python3 -B "$src/prepare.py" "$work/tree" >>"$work/prepare.log"
build_variant 10 outer-single-packed
cargo test --manifest-path "$s/Cargo.toml" --locked --offline --release --features outer-single-packed \
    --lib -- --test-threads=1 --nocapture >"$work/lib.log" 2>&1
python3 -B "$src/compare.py" "$work/tree" "$native" "$work/v7" "$work/v10" "$work/results" \
    --sampled | tee "$work/benchmark.log"
audit=()
if [[ -f "$wrap/build/b3-v7-two-four-20261213/packing-audit/packing.csv" ]]; then
    audit=(--v7-audit "$wrap/build/b3-v7-two-four-20261213/packing-audit")
fi
python3 -B "$src/report.py" "$work/tree" "$work/results" "$work/lib.log" "${audit[@]}"
cd "$work/results"
find . -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
sha256sum -c --quiet SHA256SUMS
