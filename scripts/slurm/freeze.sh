#!/usr/bin/env bash
# Put the last commit into the frozen copy that the jobs run from (<keep>/run), so that editing this repo never changes a running job.
# Only run it when no job is running from the copy: bash reads its scripts while they run.
set -euo pipefail
cd "$(dirname "$0")/../.."; RUN=${1:?usage: freeze.sh COPY_DIR (a frozen code copy, e.g. <keep>/run)}
[ -z "$(git status --porcelain)" ] || { echo "[freeze] commit first" >&2; exit 1; }
if [ -d "$RUN" ]; then git -C "$RUN" checkout -q --detach "$(git rev-parse HEAD)"; else git worktree add -q --detach "$RUN" HEAD; fi
sed "s#^repo:.*#repo: $RUN#" configs/paths.local.yaml > "$RUN/configs/paths.local.yaml"
echo "[freeze] $RUN = $(git -C "$RUN" log -1 --format='%h %s')"
