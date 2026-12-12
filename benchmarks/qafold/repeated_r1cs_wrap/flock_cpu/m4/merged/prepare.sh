#!/usr/bin/env bash
# Apply the measured M4 kernels to a fresh QAFold tree, or restore the frozen one.
set -euo pipefail
umask 077
[[ $# == 1 || $# == 2 ]] || { echo "usage: bash prepare.sh NEW_TREE [FROZEN_SOURCE_TAR_GZ]" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
m4=$(dirname "$here")
flock=$(dirname "$m4")
wrap=$(dirname "$flock")
export RUSTUP_TOOLCHAIN=${RUSTUP_TOOLCHAIN:-1.97.1}
export CARGO_NET_OFFLINE=true
expected=5fcb46f0881554080fc0be61d8fc10c15e1ea8488ad0bf072bb3d5719d06aadd
if [[ $# == 2 ]]; then
    bundle=$(realpath -e -- "$2")
    [[ $(sha256sum < "$bundle" | cut -d' ' -f1) == 4a1275346566d4e7a2cd6d1be39fe2e5765d72ad585fcef4140f27c254d0d21b ]] || {
        echo "Unexpected merged source archive" >&2
        exit 1
    }
    mkdir -- "$1"
    cd -- "$1"
    tar -xzf "$bundle"
else
    (cd "$m4" && sha256sum --quiet -c fixed.sha256)
    bash "$flock/prepare.sh" "$1"
    cd -- "$1"
    sha256sum --quiet -c manifest.sha256
    dest=benchmarks/qafold/repeated_r1cs_wrap
    cp "$wrap"/{model-capacities.json,test_extension_plan.py} "$dest/"
    patch --batch --fuzz=0 -p1 < "$m4/m4.patch"
    sha256sum --quiet -c "$m4/m4manifest.sha256"
    patch --batch --fuzz=0 -p1 < "$m4/defaults.patch"
    sha256sum --quiet -c "$m4/defaults.sha256"
    patch --batch --fuzz=0 -p1 < "$here/merged.patch"
    find .cargo benchmarks qafold binius vendor study.py run.sh -type f \
        ! -path 'vendor/binius-*' ! -path '*/__pycache__/*' -print0 |
        LC_ALL=C sort -z | xargs -0 sha256sum > merged-source.sha256
fi
echo "$expected  merged-source.sha256" | sha256sum --quiet -c -
sha256sum --quiet -c merged-source.sha256
echo "Verified merged v7 source in $PWD"

