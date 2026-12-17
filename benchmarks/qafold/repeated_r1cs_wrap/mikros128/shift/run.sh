#!/usr/bin/env bash
set -euo pipefail
umask 077
if [[ $# != 2 && ( $# != 3 || ${3-} != --policies ) ]]; then
    echo "usage: bash run.sh NATIVE_BIN_DIR NEW_DIRECTORY [--policies]" >&2
    exit 2
fi
native=$(realpath -e "$1")
for exe in parcomm-qafold parcomm-qafold-koalabear-8b; do test -x "$native/$exe"; done
src=$(cd "$(dirname "$0")" && pwd)
wrap=$(cd "$src/../.." && pwd)
export RUSTUP_TOOLCHAIN=1.97.1 RUSTFLAGS="-C target-cpu=native" CARGO_NET_OFFLINE=true
export RAYON_NUM_THREADS=4
unset PARCOMM_SHIFT_RECOMPUTE
python3 -B -c 'import blake3'
mkdir -- "$2"
work=$(cd "$2" && pwd)
export CARGO_TARGET_DIR="$work/target"
s=benchmarks/qafold/repeated_r1cs_wrap
bash "$wrap/flock_cpu/m4/merged/prover/prepare_b3.sh" "$work/tree" >"$work/prepare.log" 2>&1
cd "$work/tree"
for stage in .. ../single ../implicit; do
    python3 -B "$src/$stage/prepare.py" "$work/tree" >>"$work/prepare.log"
done
build_variant() {
    cargo build --manifest-path "$s/Cargo.toml" --locked --offline --release --features outer-single-packed --bin model_zk
    cp "$CARGO_TARGET_DIR/release/model_zk" "$work/$1"
}
python3 -B "$src/prepare.py" "$work/tree" --profile-only >>"$work/prepare.log"
if [[ ${3-} != --policies ]]; then build_variant implicit; fi
python3 -B "$src/prepare.py" "$work/tree" --optimize-only >>"$work/prepare.log"
bins=("$work/implicit" "$work/prefix")
if [[ ${3-} == --policies ]]; then
    export PARCOMM_SHIFT_RECOMPUTE=1
    build_variant stream
    python3 -B "$src/check_shift.py" "$work/tree" >"$work/stream-check.log" 2>&1
    bins=("$work/stream" "$work/prefix" --policies)
    unset PARCOMM_SHIFT_RECOMPUTE
fi
build_variant prefix
python3 -B "$src/check_shift.py" "$work/tree" >"$work/prefix-check.log" 2>&1
cargo test --manifest-path "$s/Cargo.toml" --locked --offline --release --features outer-single-packed \
    --lib -- --test-threads=1 --nocapture >"$work/tests.log" 2>&1
python3 -B "$src/compare.py" "$work/tree" "$native" "${bins[@]}" "$work/results" \
    --sampled | tee "$work/benchmark.log"
python3 -B "$src/report.py" "$work/tree" "$work/results"
cd "$work/results"
find . -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
sha256sum -c --quiet SHA256SUMS
