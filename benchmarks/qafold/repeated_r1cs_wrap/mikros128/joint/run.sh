#!/usr/bin/env bash
# Prepare a private working directory. The optional native binaries enable the paired run.
set -euo pipefail
umask 077
if (( $# < 1 || $# > 2 )); then
    echo 'usage: bash run.sh NEW_DIRECTORY [NATIVE_BIN_DIR]' >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
if (( $# == 2 )); then
    native=$(realpath -e "$2")
    for exe in parcomm-qafold parcomm-qafold-koalabear-8b; do test -x "$native/$exe"; done
fi
export RUSTUP_TOOLCHAIN=1.97.1 RUSTFLAGS=-Ctarget-cpu=native CARGO_NET_OFFLINE=true
export RAYON_NUM_THREADS=6 CARGO_PROFILE_RELEASE_DEBUG=0
unset PARCOMM_SHIFT_RECOMPUTE PARCOMM_DIRECT_FRI PARCOMM_CHECK_CONTROL
python3 -B -c 'import blake3'
mkdir -- "$1"
work=$(cd "$1" && pwd)
export CARGO_TARGET_DIR="$work/target"
s=benchmarks/qafold/repeated_r1cs_wrap
bash "$here/../fast_commit/prepare.sh" "$work/tree" >"$work/prepare.log" 2>&1
python3 -B "$here/../stream_cap/prepare.py" "$work/tree"
cd "$work/tree"
opts=(--manifest-path "$s/Cargo.toml" --features outer-packed-guard --locked --offline --release)
build() {
    cargo build "${opts[@]}" --bin model_zk >"$work/$1.build" 2>&1
    cp "$CARGO_TARGET_DIR/release/model_zk" "$work/$1"
}
if (( $# == 2 )); then build model-v16-cap; fi
python3 -B "$here/prepare.py" "$work/tree"
find binius/crates "$s" -type f ! -path '*/__pycache__/*' -print0 |
    LC_ALL=C sort -z | xargs -0 sha256sum >joint.sha256
build model-joint
python3 -B "$here/shift/verify.py" "$work/tree" >"$work/shift.test" 2>&1
python3 -B "$here/spartan/check_spartan.py" "$work/tree" >"$work/spartan.test" 2>&1
cargo test "${opts[@]}" --lib --test check_stream_mask --test check_joint_pcs \
    -- --test-threads=1 >"$work/library.test" 2>&1
grep 'test result:' "$work/library.test"
sha256sum --quiet -c joint.sha256
cd "$work"
install -m700 "$here/launch.sh" run_outer
./run_outer --help >/dev/null
echo "v16 joint prover: $work/run_outer"
if (( $# == 2 )); then
    python3 -B "$here/../fast_commit/smoke.py" "$work/tree" "$work/model-joint" "$native" | tee smoke.log
    python3 -B "$here/../stream_cap/compare_local.py" --joint "$work/tree" "$native" \
        "$work/model-v16-cap" "$work/model-joint" "$work/paired" | tee paired.log
    sha256sum model-v16-cap model-joint "$native"/parcomm-qafold{,-koalabear-8b} >binaries.sha256
    find paired *.test *.log -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >SHA256SUMS
    sha256sum --quiet -c binaries.sha256
    sha256sum --quiet -c SHA256SUMS
fi
