#!/usr/bin/env bash
# Compare one optional prover-only patch on a disposable copy of a prepared tree.
set -euo pipefail
umask 077
[[ $# == 2 ]] || { echo "usage: bash run.sh PREPARED_V11_TREE NEW_DIRECTORY" >&2; exit 2; }
source_tree=$(realpath -e "$1")
test -f "$source_tree/b3-v7-source.sha256"
test ! -e "$source_tree/.git"
src=$(cd "$(dirname "$0")" && pwd)
work=$(realpath -m "$2")
[[ $work != "$source_tree"/* ]]
mkdir -- "$work"
cd "$work"
mkdir reference
cp -a "$source_tree" tree
wrap=benchmarks/qafold/repeated_r1cs_wrap
cp "$src/../intmul/check_intmul.rs" "tree/$wrap/src/bin/"
export RUSTUP_TOOLCHAIN=1.97.1 RUSTFLAGS=-Ctarget-cpu=native CARGO_NET_OFFLINE=true
export CARGO_PROFILE_RELEASE_DEBUG=0 CARGO_TARGET_DIR="$work/target" RAYON_NUM_THREADS=4
build() {
    (cd tree && cargo build --manifest-path "$wrap/Cargo.toml" --bin check_intmul \
        --locked --release --offline --features outer-karatsuba) >"$1-build.log" 2>&1
    cp "$CARGO_TARGET_DIR/release/check_intmul" "$1"
}
build base
./base reference record >baseline.log
python3 -B "$src/prepare.py" "$work/tree"
build candidate
./candidate reference compare >cand-small.log
for n in 1000003 600001; do
    for bin in base candidate; do
        if [[ "$bin" == base ]]; then action=record; else action=compare; fi
        /usr/bin/time -f '%e %M %x' -o "$bin-$n.rss" "./$bin" reference "$action" "$n" >"$bin-$n.log"
        cat "$bin-$n.log" "$bin-$n.rss"
    done
done
sha256sum base candidate reference/*.bin >SHA256SUMS
sha256sum --quiet -c SHA256SUMS
