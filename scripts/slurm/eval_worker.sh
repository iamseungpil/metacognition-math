#!/usr/bin/env bash
# One evaluation worker on one GPU. usage: eval_worker.sh LIST [LIST ...]      LIST lines: NAME MODEL_DIR SAMPLES SET  (scripts/exp/eval_todo.py)
# A claim folder per line keeps two workers off the same evaluation. A failed evaluation is renamed, so a later job can try it again.
set -uo pipefail
cd "${REPO:-/appsdata/x3900a01/seungpil/rlbt/run}" || exit 2
. scripts/exp/paths.sh
[ -z "${SLURM_LOCALID:-}" ] || [ "${SLURM_NTASKS:-1}" = 1 ] || export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 PROMPT_VARIANT=base_boxed; rc=0
sleep $((RANDOM % 15))
for list in "$@"; do
  mkdir -p "$list.claims"
  while read -r name model k set; do
    case "$name" in ''|'#'*) continue ;; esac
    claim="$list.claims/${name}_${set}_k$k"; mkdir "$claim" 2>/dev/null || continue
    echo "${SLURM_JOB_ID:-local}" > "$claim/job"
    echo "[worker] $(date '+%F %T') $(hostname) gpu ${CUDA_VISIBLE_DEVICES:-?}: $name $set x$k"
    if EVAL_K=$k bash scripts/exp/eval.sh "$name" "$model" "$set" > "$claim/log" 2>&1; then touch "$claim/done"
    else echo "[worker] FAILED $name $set x$k: $claim.failed.${SLURM_JOB_ID:-local}/log"; mv "$claim" "$claim.failed.${SLURM_JOB_ID:-local}"; rc=1; fi
  done < "$list"
done
exit $rc
