#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
[[ $(id -u) != 0 ]] || {
  echo 'Run as an ordinary user.' >&2; exit 2
}
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
upstream=${FLASHPROVE_UPSTREAM:-"$root/production_upstream"}
build=${1:?usage: bash build_production_models.sh NEW_BUILD}
source "$root/production_source.sh"
check_production_source "$upstream"
python3 -c 'import numpy'
mkdir "$build"

flags=(-std=c++17 -O2 -fopenmp -DBLK_FIELD=2 -DBLK_HASH=1 -DSERVING_BUILD
  -I "$upstream/blocks" -I "$upstream/prover")
for name in production_bench production_layout_dump production_test production_lin_test; do
  "${CXX:-g++}" "${flags[@]}" "$root/cpu/$name.cpp" -o "$build/$name"
done
"$build/production_test"
"$build/production_lin_test"
python3 "$root/test_production_inputs.py" "$build/production_layout_dump"
