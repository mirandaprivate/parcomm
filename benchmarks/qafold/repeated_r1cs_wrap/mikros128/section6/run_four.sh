#!/usr/bin/env bash
# One matched four-case run in an isolated directory next to the v16 baseline.
set -euo pipefail
umask 077
ulimit -c 0
cd "$(dirname "$0")"
exec 9>run.lock
flock -n 9
[[ ! -e run.pid && ! -e exit.status && ! -e evidence && ! -e private ]]
echo $$ >run.pid
trap 'rc=$?; echo "$rc" >exit.tmp; mv exit.tmp exit.status' EXIT
root="$PWD"
base="$HOME/parcomm-v16-joint-four-20261217"
s=benchmarks/qafold/repeated_r1cs_wrap
export LC_ALL=C PATH="$HOME/.cargo/bin:$PATH" RUSTUP_TOOLCHAIN=pcs-rust1971-all32
export CARGO_BUILD_JOBS=20 CARGO_NET_OFFLINE=true PYTHONDONTWRITEBYTECODE=1
export RUSTFLAGS="-C target-cpu=native" CARGO_PROFILE_RELEASE_DEBUG=0
unset CARGO_ENCODED_RUSTFLAGS PARCOMM_SHIFT_RECOMPUTE PARCOMM_M4_LEVEL PARCOMM_GFNI PARCOMM_DIRECT_FRI PARCOMM_FUSE_NTT PARCOMM_BORROW_SCHEDULE
export PARCOMM_OUTER_MEMORY_BYTES=365072220160 PARCOMM_OUTER_TREE_CACHE_BYTES=268435456
export PARCOMM_OUTER_CHIP_PROFILE=1 PARCOMM_OUTER_TREE_PROFILE=1 PARCOMM_STREAM_MASK=1 PARCOMM_STREAM_CAP=1 PARCOMM_CUT_LOG=14
export PYTHONPATH="$HOME/parcomm-v10-active-prefix-four-20261216/python:$HOME/parcomm-model-zk-20261212/python-deps"
mkdir -m700 evidence private bin smoke
date -u -Is >evidence/started.utc
sha256sum -c --quiet manifest.sha256
cp manifest.sha256 run_case.py run_four.sh evidence/
test "$(cat "$base/exit.status")" = 0
grep -q '^ALL_REQUESTED_CASES_VERIFIED$' "$base/run.log"
cp "$base"/evidence/{expected-inputs.json,converters.sha256} evidence/
echo '6f7c91a0bdf151a4a52f067b4953c4a6295b49f80747bb6f9da2b1f3a19734e7  evidence/expected-inputs.json' | sha256sum -c -
sha256sum --quiet -c evidence/converters.sha256
[[ ! -e tree/vendor ]]
cp -a "$base/tree/vendor" tree/
(cd tree; find vendor -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum) >evidence/vendor.digest
grep -q '^a26e0c23f863ada0470b9cef5b9be27bade4af672ba2359b870ad33ece39a43c  -$' evidence/vendor.digest
(date -u; uptime; free -h; lscpu; rustc -Vv; cargo -V; python3 -c 'import blake3,numpy;print(numpy.__version__)') >evidence/host.log
rustc -V | grep '^rustc 1\.97\.1 '
env | grep -E '^PARCOMM_(OUTER_MEMORY_BYTES|OUTER_TREE_PROFILE|OUTER_TREE_CACHE_BYTES|OUTER_CHIP_PROFILE|STREAM_MASK|STREAM_CAP|CUT_LOG)=' | sort >evidence/options.txt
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
        if ((avail >= $2 * 1048576)) && awk -v load="$load" 'BEGIN{exit !(load<=30)}'; then break; fi
        sleep 30
    done
}
stage true
echo "$(date -u +%FT%TZ) build"
(
    cd "$root/tree"
    CARGO_TARGET_DIR="$root/build/outer" cargo build --manifest-path "$s/Cargo.toml" --locked --offline --release --features outer-section6 --bin section6-zk
    cp "$root/build/outer/release/section6-zk" "$root/bin/"
    cd "$root/native-src"
    for f in f65521 koalabear; do
        CARGO_TARGET_DIR="$root/build/$f" cargo build --manifest-path "qafold/$f/Cargo.toml" --locked --offline --release --features section6 --example section6
        cp "$root/build/$f/release/examples/section6" "$root/bin/$f"
    done
) >evidence/build.log 2>&1
sha256sum bin/* >evidence/binaries.sha256
for f in f65521 koalabear; do
    stage python3 -B run_case.py "$f" | tee -a evidence/smoke.log
done
echo SMOKE_PASSED | tee evidence/flags.log
for key in 8b8 8b16 70b8 70b16; do
    minimum=200
    if [[ $key == 70b* ]]; then minimum=340; fi
    wait_idle "$key" "$minimum"
    echo "$(date -u +%FT%TZ) $key start"
    stage python3 -B run_case.py "$key" --baseline "$base" 2>>evidence/scopes.log | tee -a evidence/timeline
    echo "$key VERIFIED" | tee -a evidence/flags.log
done
echo ALL_REQUESTED_CASES_VERIFIED | tee -a evidence/flags.log
date -u -Is >evidence/finished.utc
(cd evidence; find . -type f ! -name artifacts.sha256 -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >artifacts.sha256; sha256sum --quiet -c artifacts.sha256)
tar -cf results.tar evidence
sha256sum results.tar >results.sha256
