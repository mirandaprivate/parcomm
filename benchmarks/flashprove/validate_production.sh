#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
upstream=${FLASHPROVE_UPSTREAM:-"$root/production_upstream"}
source "$root/production_source.sh"
if [[ $(id -u) == 0 ]]; then
  echo 'Run as an ordinary user.' >&2
  exit 2
fi
if [[ -z ${FLASHPROVE_UPSTREAM:-} && ! -e "$upstream" ]]; then
  git clone --no-checkout https://github.com/anthropics/FlashProve.git "$upstream"
  git -C "$upstream" checkout --detach "$revision"
fi
check_production_source "$upstream"
build=$(mktemp -d "${TMPDIR:-/tmp}/flashprove-production.XXXXXXXX")
echo "build=$build"
echo "upstream=$revision"
"${CXX:-g++}" --version | head -n 1
flags=(-std=c++17 -O2 -fopenmp -DBLK_FIELD=2 -DBLK_HASH=1 -I "$upstream/blocks" -I "$upstream/prover" -I "$root/cpu")
for name in production_test production_lin_test production_bench production_lifecycle_test; do
  "${CXX:-g++}" "${flags[@]}" -DSERVING_BUILD "$root/cpu/$name.cpp" -o "$build/$name"
done
"$build/production_test"
"$build/production_lin_test"
"$build/production_lifecycle_test"
"$build/production_lin_test" fixture "$build/input"
"$build/production_bench" prove "$build/input.policy" 100 "$build/result" "$build/input.W" 4 10 3
"$build/production_bench" verify "$build/input.policy" 100 "$build/result"
# Compatibility with the previous standalone CPU path; synthetic tests only.
"${CXX:-g++}" "${flags[@]}" "$root/cpu/equivalence_test.cpp" -o "$build/equivalence"
"$build/equivalence"
echo 'PASS production CPU PCS validation and legacy compatibility'
