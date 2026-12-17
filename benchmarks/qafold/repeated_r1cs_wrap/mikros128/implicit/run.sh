#!/usr/bin/env bash
# Use the pinned offline build of the single-packed wrapper.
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
python3 -B "$src/../single/prepare.py" "$work/tree" >>"$work/prepare.log"
build_variant() {
    cargo build --manifest-path "$s/Cargo.toml" --locked --offline --release --features outer-single-packed --bin model_zk
    cp "$CARGO_TARGET_DIR/release/model_zk" "$work/$1"
}
build_variant single
python3 -B "$src/prepare.py" "$work/tree" >>"$work/prepare.log"
build_variant implicit
cargo test --manifest-path "$s/Cargo.toml" --locked --offline --release --features outer-single-packed \
    --lib -- --test-threads=1 --nocapture >"$work/tests.log" 2>&1
python3 -B "$src/compare.py" "$work/tree" "$native" "$work/single" "$work/implicit" "$work/results" \
    --sampled | tee "$work/benchmark.log"
python3 -B "$src/report.py" "$work/tree" "$work/results"
cd "$work/results"
printf 'case,operation_words,logical_rows,template_rows,logical_references\n' > sizing.csv
sed -n 's/.*SIZING,//p' "$work/tests.log" >> sizing.csv
test "$(wc -l < sizing.csv)" -eq 5
find . -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
sha256sum -c --quiet SHA256SUMS
