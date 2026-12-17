#!/usr/bin/env bash
# Prepare an isolated all-BLAKE3 tree. A native directory also requests the paired experiment.
set -euo pipefail
umask 077
if (( $# < 1 || $# > 2 )); then
    echo "usage: bash run.sh NEW_DIRECTORY [NATIVE_BIN_DIR]" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
if (( $# == 2 )); then
    native=$(realpath -e "$2")
    for exe in parcomm-qafold parcomm-qafold-koalabear-8b; do test -x "$native/$exe"; done
fi
export RUSTUP_TOOLCHAIN=1.97.1 RUSTFLAGS=-Ctarget-cpu=native CARGO_NET_OFFLINE=true
export RAYON_NUM_THREADS=6 CARGO_PROFILE_RELEASE_DEBUG=0
unset PARCOMM_SHIFT_RECOMPUTE PARCOMM_STREAM_MASK PARCOMM_DIRECT_FRI
python3 -B -c 'import blake3'
mkdir -- "$1"
work=$(cd "$1" && pwd)
export CARGO_TARGET_DIR="$work/target"
s=benchmarks/qafold/repeated_r1cs_wrap
bash "$here/prepare.sh" "$work/tree" >"$work/prepare.log" 2>&1
cd "$work/tree"
opts=(--manifest-path "$s/Cargo.toml" --locked --offline --release)
build() {
    cargo build "${opts[@]}" --features "$2" --bin model_zk >"$work/$1.build" 2>&1
    cp "$CARGO_TARGET_DIR/release/model_zk" "$work/model-$1"
    cargo test "${opts[@]}" --features "$2" --lib -- --test-threads=1 --nocapture >"$work/$1.test" 2>&1
    tail -3 "$work/$1.test"
}
if (( $# == 2 )); then
    build v14 outer-offset-suffix
    build v15 outer-blake3
fi
build v16 outer-packed-guard
for mode in PARCOMM_STREAM_MASK=1 PARCOMM_STREAM_MASK=0 PARCOMM_DIRECT_FRI=0; do
    env "$mode" cargo test "${opts[@]}" --features outer-packed-guard --test check_stream_mask \
        -- --nocapture >"$work/$mode.test" 2>&1
done
sha256sum --quiet -c generated.sha256
cd "$work"
cat > run_outer <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
exec python3 -B "$root/tree/benchmarks/qafold/repeated_r1cs_wrap/run_outer.py" \
    "$@" --bin "$root/model-v16" --outer-version 16
EOF
chmod 700 run_outer
echo "BLAKE3 model wrapper: $work/run_outer"
if (( $# == 2 )); then
    python3 -B "$here/smoke.py" "$work/tree" "$work/model-v16" "$native" | tee smoke.log
    python3 -B "$here/../single/compare.py" "$work/tree" "$native" "$work/model-v14" "$work/model-v16" \
        "$work/fullhash17" --dots --v14-v16 "$work/model-v15" 2>&1 | tee fullhash17.log
    python3 -B "$here/audit.py" fullhash17 results.csv
    sha256sum model-v* "$native"/parcomm-qafold{,-koalabear-8b} >binaries.sha256
    find fullhash17 results.csv smoke.log fullhash17.log *.test *.build -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >SHA256SUMS
    sha256sum --quiet -c binaries.sha256
    sha256sum --quiet -c SHA256SUMS
fi
