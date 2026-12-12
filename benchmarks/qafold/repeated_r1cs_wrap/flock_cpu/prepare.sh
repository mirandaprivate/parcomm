#!/usr/bin/env bash
# Create a separate, offline build. Do not patch a shared cargo checkout.
set -euo pipefail
umask 077
test "$#" = 1 || { echo 'usage: bash prepare.sh NEW-DIRECTORY' >&2; exit 2; }
src=$(cd "$(dirname "$0")" && pwd)
p=$(dirname "$src")
export RUSTUP_TOOLCHAIN=${RUSTUP_TOOLCHAIN:-1.97.1}
rev=487127b4af96f5d0c0bf2c960fcd0c706ef13b11
checkout=
for repo in "${CARGO_HOME:-$HOME/.cargo}"/git/checkouts/binius64-*/487127b*; do
    if [[ -d "$repo" && $(git -C "$repo" rev-parse HEAD) = "$rev" ]]; then checkout="$repo"; break; fi
done
test -n "$checkout" || { echo 'Fetch the pinned Binius64 dependency first.' >&2; exit 1; }
mkdir -- "$1"
cd "$1"
root=$PWD
w=benchmarks/qafold/repeated_r1cs_wrap
f=benchmarks/qafold/binary_wrap
mkdir -p "$w" "$f"/{src,fixtures} qafold/koalabear/vendor binius .cargo
git -C "$checkout" archive "$rev" Cargo.toml crates LICENSE-Apache-2.0.txt LICENSE-MIT.txt | tar -x -C binius
patch --batch --fuzz=0 -p1 < "$src/binius.patch"
cp -r "$p"/{Cargo.toml,Cargo.lock,src,tests,opening_gadgets} "$w/"
cp "$p"/{run_outer,run_collection_wrap,run_path_wrap,projection_workload,test_outer,export_paths}.py "$w/"
cp -r "$p"/../binary_wrap/fixtures/{src,Cargo.toml} "$f/fixtures/"
cp "$p"/../binary_wrap/src/{circuit,collection_eo,collection_transcript,field,hash_batch,hashes,interleaved,model_decide,model_opening,model_wire,pcs_algebra,sampler,transcript,model_pcs,model_collection}.rs "$f/src/"
for name in blake2s_simd qafold; do
    lib=qafold/koalabear/vendor/$name
    mkdir -p "$lib"
    cp -r "$p"/../../../"$lib"/{src,Cargo.toml} "$lib/"
done
cp -r "$p"/../../../qafold/koalabear/vendor/qafold/benches qafold/koalabear/vendor/qafold/
cp "$src/outer_merkle.rs" "$w/src/"
cp "$src/flock_cpu.rs" "$w/tests/"
cp "$src/profile_v7.py" "$w/profile_variants.py"
cp "$src"/{run.sh,study.py} .
cargo vendor --offline --locked --versioned-dirs --manifest-path "$w/Cargo.toml" vendor > .cargo/config.toml
python3 - "$w" <<'PY'
from pathlib import Path
import sys
target=Path(sys.argv[1])/'Cargo.toml'
with target.open("a") as f:
    print('\n[patch."https://github.com/binius-zk/binius64"]', file=f)
    for lib in sorted(Path("vendor").glob("binius-*-0.1.0")):
        name=lib.name[:-6]
        src='../../../binius/crates/'+name[7:]
        assert (target.parent/src).is_dir(),src
        print(name+' = {path = "'+src+'"}',file=f)
PY
cargo metadata --format-version 1 --offline --manifest-path "$w/Cargo.toml" >/dev/null
find .cargo benchmarks qafold binius vendor study.py run.sh -type f ! -path 'vendor/binius-*' ! -path '*/__pycache__/*' -print0 | sort -z | xargs -0 sha256sum > manifest.sha256
printf 'Isolated build ready in %s\n' "$root"
