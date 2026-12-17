#!/usr/bin/env bash
# Run each 8B input once. Keep private streams and diagnostics off the public archive.
set -euo pipefail
umask 077
ulimit -c 0
cd "$(dirname "$0")"
exec 9>run.lock
flock -n 9
[[ ! -e run.pid && ! -e evidence && ! -e exit.status ]] || exit 3
echo $$ >run.pid
trap 'rc=$?; printf "%s\n" "$rc" >exit.tmp; mv exit.tmp exit.status' EXIT
export LC_ALL=C PATH="$HOME/.cargo/bin:$PATH" RUSTUP_TOOLCHAIN=pcs-rust1971-all32
export CARGO_BUILD_JOBS=20 CARGO_NET_OFFLINE=true RAYON_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
export RUSTFLAGS="-C target-cpu=native" CARGO_TARGET_DIR="$PWD/tree/target" CARGO_PROFILE_RELEASE_DEBUG=0
unset CARGO_ENCODED_RUSTFLAGS PARCOMM_SHIFT_RECOMPUTE PARCOMM_M4_LEVEL PARCOMM_GFNI PARCOMM_DIRECT_FRI PARCOMM_FUSE_NTT PARCOMM_BORROW_SCHEDULE
export PARCOMM_OUTER_MEMORY_BYTES=365072220160 PARCOMM_OUTER_TREE_CACHE_BYTES=268435456
export PARCOMM_OUTER_CHIP_PROFILE=1 PARCOMM_OUTER_TREE_PROFILE=1 PARCOMM_STREAM_MASK=1 PARCOMM_STREAM_CAP=1 PARCOMM_CUT_LOG=14
prev="$HOME/parcomm-v10-active-prefix-four-20261216"
export PYTHONPATH="$prev/python:$HOME/parcomm-model-zk-20261212/python-deps"
s=benchmarks/qafold/repeated_r1cs_wrap
mkdir -m700 evidence private native
date -u -Is >started.utc
sha256sum --quiet -c manifest.sha256
cp manifest.sha256 evidence/
test "$(cat "$prev/exit.status")" = 0
grep -q '^ALL_REQUESTED_CASES_VERIFIED$' "$prev/run.log"
(cd "$prev/evidence"; sha256sum --quiet -c - <<'SUMS'
6f7c91a0bdf151a4a52f067b4953c4a6295b49f80747bb6f9da2b1f3a19734e7  expected-inputs.json
77faf6082305a81676821b8b988cbac4e390246335443dfe416b70cdc77a1093  plans.json
db96ca9c42e12d40d7945508969f8eeb015e761554934e82028da72cd5aabfac  converters.sha256
5a1ad0eb2fc2b1393b6e135c6e898104b61975e1c4c2c2cf2e12991141b64137  binaries.sha256
SUMS
)
cp "$prev"/evidence/{expected-inputs.json,plans.json,converters.sha256} evidence/
cp "$prev/evidence/binaries.sha256" evidence/previous-binaries.sha256
cp evidence/expected-inputs.json .
cp "$prev"/native/{parcomm-qafold,parcomm-qafold-koalabear-8b} native/
grep '  native/' evidence/previous-binaries.sha256 | sha256sum --quiet -c -
sha256sum --quiet -c evidence/converters.sha256
cp -a "$HOME/parcomm-v10-intmul-four-20261216/tree/vendor" tree/
(cd tree; find vendor -type f ! -path 'vendor/binius-*' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum) >evidence/vendor.digest
grep -q '^cadb559c9dbda934fc7e664c41eb16663c12de7a299a2cf00219e7f1061bdbf4  -$' evidence/vendor.digest
sha256sum tree/"$s"/*.py smoke.py run_model.py run_once.sh >evidence/runner.sha256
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
        if ((avail >= 209715200)) && awk -v load="$load" 'BEGIN{exit !(load<=30)}'; then break; fi
        sleep 30
    done
}
stage true
echo "$(date -u +%FT%TZ) build"
(
    cd tree
    cargo build --manifest-path "$s/Cargo.toml" --release --offline --locked --features outer-packed-guard --bin model_zk
) >evidence/build.log 2>&1
sha256sum native/* tree/target/release/model_zk >evidence/binaries.sha256
echo "$(date -u +%FT%TZ) tests"
(
    cd tree
    cargo test --manifest-path "$s/Cargo.toml" --release --offline --locked --features outer-packed-guard --lib -- --test-threads=1
) >evidence/tests.log 2>&1
grep -q '^test result: ok.* 0 failed' evidence/tests.log
grep -q 'stream_cap_matches_full_tree_transcript .* ok' evidence/tests.log
grep -q 'reject_mixed_outer_hashes_below_frame .* ok' evidence/tests.log
stage python3 -B smoke.py tree tree/target/release/model_zk native >evidence/smoke.log 2>&1
test "$(grep -c 'Verified v16 CLI' evidence/smoke.log)" = 2
echo "$(date -u +%FT%TZ) smoke passed"
rc=0
for k in 8b8 8b16; do
    wait_idle "$k"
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
sha256sum --quiet -c manifest.sha256
cp run.log evidence/runner.log
(cd evidence; find . -type f ! -name artifacts.sha256 -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >artifacts.sha256; sha256sum --quiet -c artifacts.sha256)
tar -cf results.tar evidence
sha256sum results.tar >results.sha256
if [[ "$rc" == 0 ]]; then echo ALL_REQUESTED_CASES_VERIFIED; fi
exit "$rc"
