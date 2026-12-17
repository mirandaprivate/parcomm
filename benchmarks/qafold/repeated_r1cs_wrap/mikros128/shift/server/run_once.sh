#!/usr/bin/env bash
# Dedicated run directory only. All model stages are sequential and single-use.
set -euo pipefail
umask 077
ulimit -c 0
cd "$(dirname "$0")"
exec 9>run.lock
flock -n 9
test ! -e run.pid && test ! -e evidence && test ! -e exit.status || exit 3
echo $$ >run.pid
trap 'rc=$?; printf "%s\n" "$rc" >exit.tmp; mv exit.tmp exit.status' EXIT
export LC_ALL=C PATH="$HOME/.cargo/bin:$PATH" RUSTUP_TOOLCHAIN=pcs-rust1971-all32
export CARGO_BUILD_JOBS=20 CARGO_NET_OFFLINE=true RAYON_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/python:$HOME/parcomm-model-zk-20261212/python-deps"
export RUSTFLAGS="-C target-cpu=native" CARGO_TARGET_DIR="$PWD/tree/target"
unset CARGO_ENCODED_RUSTFLAGS PARCOMM_SHIFT_RECOMPUTE PARCOMM_M4_LEVEL PARCOMM_GFNI PARCOMM_CUT_LOG PARCOMM_DIRECT_FRI PARCOMM_FUSE_NTT PARCOMM_BORROW_SCHEDULE
export PARCOMM_OUTER_MEMORY_BYTES=365072220160 PARCOMM_OUTER_TREE_CACHE_BYTES=268435456
export PARCOMM_OUTER_CHIP_PROFILE=1 PARCOMM_OUTER_TREE_PROFILE=1
old="$HOME/parcomm-b3-v7-two-four-20261213"
base="$HOME/parcomm-v4-hidden-20261212"
s=benchmarks/qafold/repeated_r1cs_wrap
mkdir -m700 evidence private native
sha256sum --quiet -c manifest.sha256
cp manifest.sha256 source.sha256 native.sha256 public.sha256 converters.sha256 evidence/
echo "8c52ec660ed67b0369b7eeb8eeee4a781f478dc04d7abed10c7fc6a2c3813c27  $old.tar.gz" |sha256sum -c -
tar -xzf "$old.tar.gz" ./tree ./python ./expected-inputs.json ./plans-final-7.json
cp -R overlay/. tree/
(cd tree; sha256sum --quiet -c ../source.sha256)
cp "$old"/native/{parcomm-qafold,parcomm-qafold-koalabear-8b} native/
sha256sum --quiet -c native.sha256
sha256sum --quiet -c converters.sha256
(cd "$old"/evidence; sha256sum --quiet -c "$OLDPWD/public.sha256")
cmp expected-inputs.json "$base/expected-inputs.json"
cp expected-inputs.json evidence/
cp plans-final-7.json evidence/plans.json
(date -u; uptime; free -h; lscpu; rustc -Vv; cargo -V; python3 -c 'import blake3,numpy;print(numpy.__version__)') >evidence/host.log
rustc -V | grep '^rustc 1\.97\.1 '
env | grep -E '^PARCOMM_(OUTER_MEMORY_BYTES|OUTER_TREE_PROFILE|OUTER_TREE_CACHE_BYTES|OUTER_CHIP_PROFILE)=' | sort >evidence/options.txt
stage() {
    systemd-run --user --scope --quiet -p MemoryMax=340G -p MemorySwapMax=0 bash -c '
        loc="/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)"
        test "$(cat "$loc/memory.max")" = 365072220160 && test "$(cat "$loc/memory.swap.max")" = 0 || exit 124
        rc=0
        "$@" || rc=$?
        echo "scope events $(tr "\n" " " < "$loc/memory.events")" >&2
        exit "$rc"
    ' _ "$@"
}
wait_idle() {
    while true; do
        avail=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
        load=$(cut -d' ' -f1 /proc/loadavg)
        echo "$(date -u +%FT%TZ) check $1 available=$avail load=$load" >>evidence/timeline
        if ((avail >= 367001600)) && awk -v load="$load" 'BEGIN{exit !(load<=30)}'; then break; fi
        sleep 30
    done
}
stage true
echo "$(date -u +%FT%TZ) build"
(
  cd tree
  opts=(--manifest-path "$s/Cargo.toml" --locked --offline --release --features outer-single-packed)
  cargo build "${opts[@]}" --bin model_zk --bin capacity_check
  python3 -B ../check_shift.py .
) >evidence/build.log 2>&1
sha256sum native/* tree/target/release/{model_zk,capacity_check} >evidence/binaries.sha256
echo "$(date -u +%FT%TZ) tests"
(cd tree; cargo test --manifest-path "$s/Cargo.toml" --locked --offline --release --features outer-single-packed --lib -- --test-threads=1) >evidence/tests.log 2>&1
grep -q '64 passed; 0 failed' evidence/tests.log
grep -q 'Matched G' evidence/build.log
stage python3 -B smoke.py >evidence/smoke.log 2>&1
test "$(grep -c 'parcomm-single-packed-v10 verified' evidence/smoke.log)" = 2
echo "$(date -u +%FT%TZ) smoke passed"
rc=0
for k in 8b8 8b16 70b8 70b16; do
    wait_idle "$k"
    echo "$(date -u +%FT%TZ) capacity $k" | tee -a evidence/timeline
    if ! stage /usr/bin/time -v tree/target/release/capacity_check "$old/evidence/$k/public" >"evidence/capacity-$k.log" 2>&1; then
        echo "$k failed public layout check"
        rc=1
        continue
    fi
    grep -q CAPACITY_OK "evidence/capacity-$k.log"
    sha256sum --quiet -c evidence/binaries.sha256
    echo "$(date -u +%FT%TZ) start $k" | tee -a evidence/timeline
    code=0
    stage python3 -B run_model.py "$k" >"private/$k.log" 2>&1 || code=$?
    echo "$(date -u +%FT%TZ) finish $k code=$code" | tee -a evidence/timeline
    if [[ "$code" != 0 ]]; then
        rc=1
        echo "$k failed, preserving evidence"
        if [[ ! -f "evidence/$k/native.rss" ]]; then break; fi
    else
        test -s "evidence/$k/result.json"
    fi
done
sha256sum --quiet -c evidence/binaries.sha256
cp run.log evidence/runner.log
(cd evidence; find . -type f ! -name artifacts.sha256 -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >artifacts.sha256; sha256sum --quiet -c artifacts.sha256)
tar -cf results.tar evidence
sha256sum results.tar >results.sha256
if [[ "$rc" == 0 ]]; then echo ALL_REQUESTED_CASES_VERIFIED; fi
exit "$rc"
