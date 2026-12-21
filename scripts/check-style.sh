#!/usr/bin/env bash
# Run from any directory. Check release code without traversing dependency snapshots.
set -euo pipefail
cd "$(dirname "$0")/.."

rust_sources() {
  find "$@" -name '*.rs' ! -path '*/target/*' ! -path '*/opening_gadgets/raw/*' -print0
}

rust_sources batch/src benchmarks/dory benchmarks/runner benchmarks/hyrax/src |
  xargs -0 rustfmt +nightly-2026-03-21 --edition 2021 --config skip_children=true --check
rust_sources qafold/section6 benchmarks/qafold/benches benchmarks/qafold_zk |
  xargs -0 rustfmt +1.97.1 --edition 2024 --config skip_children=true --check

python_sources=(scripts/*.py benchmarks/{run.py,jolt_baseline/report.py,qafold/check_terminal_cli.py}
  benchmarks/flashprove/*.py benchmarks/hyrax/run_models.py
  benchmarks/zkgpt_hyrax/{run_models,report_results,test_adapter}.py)
ruff check "${python_sources[@]}"
ruff format --check "${python_sources[@]}"

shell_sources=(scripts/check-style.sh benchmarks/flashprove/*.sh benchmarks/zkgpt_hyrax/build.sh)
shfmt -d -i 2 -ci "${shell_sources[@]}"
shellcheck -x -P SCRIPTDIR "${shell_sources[@]}"
clang-format --dry-run --Werror benchmarks/flashprove/cpu/*.{cpp,h} benchmarks/zkgpt_hyrax/bench.cpp
