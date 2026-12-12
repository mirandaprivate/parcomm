#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
mkdir logs
trap 'echo "$?" > exit.status' EXIT
test -x "$2"
sha256sum --quiet -c manifest.sha256
patch --batch --fuzz=0 -p1 <m4.patch >logs/changes.txt
sha256sum --quiet -c m4manifest.sha256
sha256sum "$2" | cut -d ' ' -f 1 > logs/verifier.sha256
sha256sum m4.patch run_m4.sh study_m4.py m4manifest.sha256 >logs/delta.sha256
export PARCOMM_M4_LEVEL=4 PARCOMM_BORROW_SCHEDULE=1
export CARGO_TARGET_DIR=$PWD/target
export RUSTUP_TOOLCHAIN=${RUSTUP_TOOLCHAIN:-pcs-rust1971-all32}
export PATH="$HOME/.cargo/bin:$PATH"
export RUSTFLAGS="-C target-cpu=native"
export RAYON_NUM_THREADS=32
export PYTHONDONTWRITEBYTECODE=1
export PARCOMM_GFNI=1 PARCOMM_CUT_LOG=12 PARCOMM_DIRECT_FRI=1 PARCOMM_FUSE_NTT=1 PARCOMM_OUTER_CHIP_PROFILE=1
export CARGO_NET_OFFLINE=true
W=benchmarks/qafold/repeated_r1cs_wrap
{
 date -u; uptime; free -h; rustc -Vv; cargo -V; lscpu
 rustc --print cfg -C target-cpu=native
} > logs/host.txt
for inst in avx512f avx512bw avx512vbmi gfni vpclmulqdq; do grep -q "target_feature=\"$inst\"" logs/host.txt; done
opts=(--manifest-path "$W/Cargo.toml" --features outer-grouped-products --release --locked --offline -j 12)
echo "building $(date -u)"
cargo test "${opts[@]}" --test flock_cpu -- --nocapture >logs/fold-test.log 2>&1
for flag in gfni_word_axis direct_masked_fri fused_worker_ntt; do grep -q "$flag=1" logs/fold-test.log; done
cargo test "${opts[@]}" --lib -- outer_merkle additive_fri >logs/merkle-test.log 2>&1
cargo build "${opts[@]}" --bin model_zk >logs/build.log 2>&1
sha256sum target/release/model_zk >logs/binary.sha256
echo "tests passed $(date -u)"
test -x "$1/parcomm-qafold"
test -x "$1/parcomm-qafold-koalabear-8b"
python3 -u study_m4.py --verify-bin "$2" --native-dir "$1" --threads 32
date -u
find logs results -type f -print0 | sort -z | xargs -0 sha256sum > results.sha256
tar czf receipts.tar.gz results.sha256 logs results
sha256sum receipts.tar.gz > receipts.sha256
