#!/usr/bin/env bash
# Build optional arithmetic and offset layers, then compare on paired private openings.
set -euo pipefail
umask 077
if (( $# != 2 && $# != 3 )); then
    echo "usage: bash run.sh NATIVE_BIN_DIR NEW_DIRECTORY [V10_MODEL_EVIDENCE]" >&2
    exit 2
fi
native=$(realpath -e "$1")
for exe in parcomm-qafold parcomm-qafold-koalabear-8b; do test -x "$native/$exe"; done
extra=()
if (( $# == 3 )); then extra=(--reference "$(realpath -e "$3")"); fi
src=$(cd "$(dirname "$0")" && pwd)
wrap=$(cd "$src/../.." && pwd)
export RUSTUP_TOOLCHAIN=1.97.1 RUSTFLAGS=-Ctarget-cpu=native CARGO_NET_OFFLINE=true
export RAYON_NUM_THREADS=6 CARGO_PROFILE_RELEASE_DEBUG=0
unset PARCOMM_SHIFT_RECOMPUTE
python3 -B -c 'import blake3'
mkdir -- "$2"
work=$(cd "$2" && pwd)
export CARGO_TARGET_DIR="$work/target"
s=benchmarks/qafold/repeated_r1cs_wrap
bash "$wrap/flock_cpu/m4/merged/prover/prepare_b3.sh" "$work/tree" >"$work/prepare.log" 2>&1
cd "$work/tree"
for stage in .. ../single ../implicit ../shift ../intmul ../karatsuba ../shared_query . ../offset_suffix; do
    python3 -B "$src/$stage/prepare.py" "$work/tree" >>"$work/prepare.log"
done
opts=(--manifest-path "$s/Cargo.toml" --locked --offline --release)
build() {
    cargo build "${opts[@]}" --features "$2" --bin model_zk >"$work/$1.build" 2>&1
    cp "$CARGO_TARGET_DIR/release/model_zk" "$work/model-$1"
    cargo test "${opts[@]}" --features "$2" --lib -- --test-threads=1 --nocapture >"$work/$3.test" 2>&1
    tail -3 "$work/$3.test"
}
build v11 outer-karatsuba ready
build v13 outer-range-table range
build v14 outer-offset-suffix suffix
if [[ ${PARCOMM_COUNT_MODEL_QUERIES:-0} == 1 ]]; then
    cargo test "${opts[@]}" --features outer-offset-suffix --lib offset_tests::full_offset_schedule \
        -- --exact --ignored --nocapture >"$work/model-counts.test" 2>&1
fi
cd "$work"
python3 -B "$src/../offset_suffix/test_offsets.py" | tee offsets.log
pair() {
    python3 -B "$src/../single/compare.py" "$work/tree" "$native" "$work/model-v11" "$work/model-$1" \
        "$work/$2" "--v11-$1" "$3" 2>&1 | tee "$2.log"
}
pair v13 range14 --sampled
pair v14 suffix17 --dots
files=(range14 suffix17 measurements)
python3 -B "$src/audit.py" "$work" "$work/measurements" "${extra[@]}"
sha256sum model-v* "$native"/parcomm-qafold{,-koalabear-8b} >binaries.sha256
find "${files[@]}" -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >SHA256SUMS
sha256sum --quiet -c binaries.sha256
sha256sum --quiet -c SHA256SUMS
