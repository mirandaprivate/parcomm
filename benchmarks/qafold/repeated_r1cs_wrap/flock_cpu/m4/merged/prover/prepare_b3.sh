#!/usr/bin/env bash
# Reuse the v7 CPU and merged planning patches on the current BLAKE3 wire.
set -euo pipefail
umask 077
[[ $# == 1 ]] || { echo "usage: bash prepare_b3.sh NEW_TREE" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
merged=$(dirname "$here")
m4=$(dirname "$merged")
flock=$(dirname "$m4")
wrap=$(dirname "$flock")
(cd "$m4" && sha256sum --quiet -c fixed.sha256)
(cd "$merged" && sha256sum --quiet -c merged.sha256)
bash "$flock/prepare.sh" "$1"
cd -- "$1"
sha256sum --quiet -c manifest.sha256
sub=benchmarks/qafold/repeated_r1cs_wrap
grep -q 'blake3_compressions' "$sub/run_outer.py"
cp "$wrap"/{model-capacities.json,test_extension_plan.py} "$sub/"
for change in "$m4/m4.patch" "$m4/defaults.patch" "$merged/merged.patch"; do
    patch --batch --forward --fuzz=0 -p1 < "$change"
done
sha256sum --quiet -c "$here/before.sha256"
find .cargo benchmarks qafold binius vendor study.py run.sh -type f \
    ! -path 'vendor/binius-*' ! -path '*/__pycache__/*' -print0 |
    LC_ALL=C sort -z | xargs -0 sha256sum > b3-v7-source.sha256
sha256sum b3-v7-source.sha256
