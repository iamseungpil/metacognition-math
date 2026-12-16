#!/usr/bin/env bash
# Get the public baseline code (GRPO, RLSD, RLRT, SDPO, OPSD) at the commit we use and apply our recorded edits.
# The edits were written again on 2026-12-17 from the notes in docs/RESULTS_cd9.md; the original server's copy was never in git.
# Not included (only a rerun of a finished baseline needs them): RLSD teacher_sync_interval, EMA teacher saving, the entropy-bonus GRPO.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; . "$HERE/../scripts/exp/paths.sh" >/dev/null
[ ! -e "$RLBT_EXT_VERL" ] || { echo "$RLBT_EXT_VERL exists already" >&2; exit 1; }
git clone https://github.com/beanie00/self-distillation-analysis "$RLBT_EXT_VERL"
cd "$RLBT_EXT_VERL"; git checkout -b hangang f067e2a; git apply "$HERE/patches/self-distillation-analysis.patch"
