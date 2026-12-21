#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exp=${1:?usage: bash build.sh EXPERIMENT_DIR}
zk_revision=8fcde848e96da815ce3324fa5e25f605d290402c
mcl_revision=0ede57b846f02298bd80995533fb789f9067d86e
src="$exp/upstream"
mcl="$exp/deps/mcl-$mcl_revision"

# Extract only the pinned sources into a fresh workspace. The original
# experiment layout with pre-extracted sources remains usable offline.
if [[ -n ${ZKGPT_UPSTREAM:-} ]]; then
  repo=$ZKGPT_UPSTREAM
  if [[ -e "$src" || -e "$mcl" ]]; then
    echo "Use a fresh experiment directory when exporting from ZKGPT_UPSTREAM." >&2
    exit 2
  fi
  git -C "$repo" cat-file -e "$zk_revision:src/hyrax.cpp"
  git -C "$repo/3rd/mcl" cat-file -e "$mcl_revision:include/mcl/bn256.hpp"
  mkdir -p "$src" "$mcl"
  git -C "$repo" archive "$zk_revision" -- src/hyrax.cpp src/hyrax.hpp \
    src/hyrax_util.hpp src/timer.cpp src/timer.hpp src/typedef.hpp |
    tar -x -C "$src" --strip-components=1
  git -C "$repo/3rd/mcl" archive "$mcl_revision" | tar -x -C "$mcl"
fi

if [[ ! -f "$src/hyrax.cpp" || ! -f "$mcl/Makefile" ]]; then
  echo "Set ZKGPT_UPSTREAM to a local zkGPT checkout with its 3rd/mcl submodule." >&2
  exit 2
fi

mkdir -p "$exp/build"
make -C "$mcl" -j4 lib/libmcl.a
"${CXX:-g++}" -std=c++17 -O3 -DNDEBUG -march=native -pthread \
  -I"$src" -I"$mcl/include" \
  "$root/bench.cpp" "$src/hyrax.cpp" "$src/timer.cpp" \
  "$mcl/lib/libmcl.a" -lcrypto -o "$exp/build/zkgpt_hyrax_bench"
sha256sum "$exp/build/zkgpt_hyrax_bench" >"$exp/build/binary.sha256"
