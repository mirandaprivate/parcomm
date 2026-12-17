#!/usr/bin/env bash
# Arguments: native BLAKE3 merged-switch binaries directory, new local working directory.
set -euo pipefail
umask 077
[[ $# == 2 ]] || { echo "usage: bash run.sh NATIVE_BIN_DIR NEW_DIRECTORY" >&2; exit 2; }
native=$(realpath -e "$1")
for exe in parcomm-qafold parcomm-qafold-koalabear-8b; do test -x "$native/$exe"; done
src=$(cd "$(dirname "$0")" && pwd)
export RUSTUP_TOOLCHAIN=1.97.1 RUSTFLAGS="-C target-cpu=native" CARGO_NET_OFFLINE=true
export RAYON_NUM_THREADS=4
python3 -B -c 'import blake3'
mkdir -- "$2"
work=$(cd "$2" && pwd)
export CARGO_TARGET_DIR="$work/target"
s=benchmarks/qafold/repeated_r1cs_wrap
bash "$src/../flock_cpu/m4/merged/prover/prepare_b3.sh" "$work/tree" >"$work/prepare.log" 2>&1
cd "$work/tree"
build_variant() {
    cargo build --locked --offline --release --manifest-path "$s/Cargo.toml" \
          --bin model_zk --features "$2"
    cp "$CARGO_TARGET_DIR/release/model_zk" "$work/model_zk_v$1"
}
build_variant 7 outer-grouped-products
python3 -B "$src/prepare.py" "$work/tree"
build_variant 8 outer-packed-control
build_variant 9 outer-packed-sums
python3 -B "$src/compare.py" "$work/tree" "$native" "$work/results" \
    --variant "7=$work/model_zk_v7" --variant "8=$work/model_zk_v8" --variant "9=$work/model_zk_v9"
cd "$src/adapter"
export CARGO_TARGET_DIR="$work/adapter-target"
cargo build --offline --locked --release --example packed
mkdir "$work/mikros"
for op in sum16 sum31 ext8 ext4 blake3 dot8 dot4; do
    /usr/bin/time -f "%x %M" -o "$work/mikros/$op.rss" \
        "$CARGO_TARGET_DIR/release/examples/packed" "$op" >"$work/mikros/$op.jsonl"
done
python3 -B "$src/summarize.py" "$work"
