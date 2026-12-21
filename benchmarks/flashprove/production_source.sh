# shellcheck shell=bash
# Shared by the two production-layout build scripts.
revision=9e2bdd8ff5bf9c62f18263d7dac189b0400b260c

check_production_source() {
  local source_dir=$1 actual
  local -a git_source=(git --no-optional-locks -C "$source_dir")
  if [[ ! -e "$source_dir/.git" || ! -f "$source_dir/prover/common/weight_layout.h" ||
    ! -f "$source_dir/prover/hash_commitment/hf_keeper.h" ||
    ! -f "$source_dir/blocks/base.h" ]]; then
    echo "Set FLASHPROVE_UPSTREAM to a full FlashProve checkout at $revision." >&2
    return 2
  fi
  # Use native Git for a Windows checkout mounted under WSL.
  if [[ "$source_dir" == /mnt/* ]] && command -v git.exe >/dev/null && command -v wslpath >/dev/null; then
    git_source=(git.exe --no-optional-locks -C "$(wslpath -w "$source_dir")")
  fi
  actual=$("${git_source[@]}" rev-parse HEAD)
  if [[ "${actual//$'\r'/}" != "$revision" ]]; then
    echo "Expected FlashProve revision $revision." >&2
    return 2
  fi
  local changes
  changes=$("${git_source[@]}" status --porcelain --untracked-files=no)
  if [[ -n "$changes" ]]; then
    echo "Upstream tracked files changed." >&2
    return 2
  fi
}
