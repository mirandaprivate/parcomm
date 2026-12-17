#!/usr/bin/env bash
# Four matched comparisons on synthetic inputs. Never read model witnesses.
set -euo pipefail
umask 077
if (( $# != 2 && $# != 3 )); then
    echo "usage: bash run.sh NATIVE_BIN_DIR NEW_DIRECTORY [V10_MODEL_EVIDENCE]" >&2
    exit 2
fi
native=$(realpath -e "$1")
for exe in parcomm-qafold parcomm-qafold-koalabear-8b; do test -x "$native/$exe"; done
extra=()
if (( $# == 3 )); then extra=(--baseline "$(realpath -e "$3")"); fi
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
for stage in .. ../single ../implicit ../shift ../intmul ../karatsuba .; do
    python3 -B "$src/$stage/prepare.py" "$work/tree" >>"$work/prepare.log"
done
opts=(--manifest-path "$s/Cargo.toml" --locked --offline --release)
build() {
    cargo build "${opts[@]}" --features "$2" --bin model_zk >"$work/$1.build" 2>&1
    cp "$CARGO_TARGET_DIR/release/model_zk" "$work/model-$1"
    cargo test "${opts[@]}" --features "$2" --lib -- --test-threads=1 --nocapture >"$work/$3.test" 2>&1
    tail -3 "$work/$3.test"
}
build v10 outer-single-packed base
build v11 outer-karatsuba ready
build v12 outer-shared-query query
cd "$work"
pair() {
    python3 -B "$src/../single/compare.py" "$work/tree" "$native" "$work/model-$1" "$work/model-$2" \
        "$work/$3" "--$1-$2" "$4" 2>&1 | tee "$3.log"
}
pair v10 v11 finalpair --sampled
pair v10 v11 widepair --dots
pair v11 v12 sharedpair --sampled
pair v11 v12 sharedwide --dots
python3 -B "$src/report.py" "$work" "$work/measurements" "${extra[@]}"
sha256sum model-v* "$native"/parcomm-qafold{,-koalabear-8b} >binaries.sha256
find finalpair widepair sharedpair sharedwide measurements -type f -print0 |
    LC_ALL=C sort -z | xargs -0 sha256sum >SHA256SUMS
sha256sum --quiet -c binaries.sha256
sha256sum --quiet -c SHA256SUMS
