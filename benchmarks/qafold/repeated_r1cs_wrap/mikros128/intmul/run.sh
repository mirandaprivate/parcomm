#!/usr/bin/env bash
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
shift_dir="$src/../shift"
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
for stage in .. ../single ../implicit ../shift; do
    python3 -B "$src/$stage/prepare.py" "$work/tree" >>"$work/prepare.log"
done
cp -a "$work/tree" "$work/baseline"
python3 -B "$src/prepare.py" "$work/tree" >>"$work/prepare.log"
opts=(--manifest-path "$s/Cargo.toml" --locked --offline --release --features outer-single-packed)
build() {
    cd "$work/$1"
    python3 -B "$src/profile.py" "$PWD"
    cp "$src/check_intmul.rs" "$s/src/bin/check_intmul.rs"
    cargo build "${opts[@]}" --bin check_intmul --bin model_zk >"$work/$2-build.log" 2>&1
    cp "$CARGO_TARGET_DIR/release/model_zk" "$work/$2-bin"
    cp "$CARGO_TARGET_DIR/release/check_intmul" "$work/$2-check"
}
build baseline baseline
build tree fused
cp "$src/check_store.rs" "$s/src/bin/check_store.rs"
cargo build "${opts[@]}" --bin check_store >"$work/store-build.log" 2>&1
"$CARGO_TARGET_DIR/release/check_store" >"$work/store.log"
cd "$work"
mkdir reference
check_kernel() {
    "./$1-check" reference "$2" >"$1-diff.log" 2>&1
    /usr/bin/time -f '%x %M' -o "$1.rss" "./$1-check" reference "$2" 1000003 >"$1-trace.log" 2>&1
}
check_kernel baseline record
check_kernel fused compare
python3 -B "$src/kernel.py" "$work"
python3 -B "$shift_dir/compare.py" "$work/tree" "$native" "$work/baseline-bin" "$work/fused-bin" \
    "$work/results" --sampled --intmul | tee compare.log
python3 -B "$shift_dir/report.py" "$work/tree" "$work/results"
(cd tree && cargo test "${opts[@]}" --lib -- --test-threads=1) >lib.log 2>&1
sha256sum baseline-bin fused-bin baseline-check fused-check reference/*.bin >binaries.sha256
find results -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >SHA256SUMS
sha256sum --quiet -c binaries.sha256
sha256sum --quiet -c SHA256SUMS
tail -4 lib.log
