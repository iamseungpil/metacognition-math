#!/bin/bash
# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a153_eval.sh (2026-11-09); only path lines differ (tests/check_copies.py).
. "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../env.sh"   # [paper_rlbt] all paths (RLBT_*)
# a153 (10-31): eval wrapper for the 893-problem Qwen3-1.7B / Qwen3-8B runs (= a141_eval_q8.sh with pm893 names): a117_full_eval.sh (AIME24/25/HMMT25 avg@16) and, if WIDE=1, a120_ext_eval.sh (MATH-500 · MATH L5 · MMLU-Pro · hdev k4).
#   usage: bash a153_eval.sh NAME ACT_DIR [WIDE=0|1] [LINEAGE_DIR]     NAME ends in _step<N>
#   After both succeeded: delete the raw step copy (our stack: dirname of ACT_DIR = keep_pm893_*/<NAME>; public: ACT_DIR's step dir if it is not the lineage's latest step / not step 100);
#   merged bf16 model: kept, except for pm893_q8_* steps < 100 (16 GB each; generation texts stay in eval/) - disk rule < 80 %.
set -euo pipefail
NAME=${1:?NAME}; ACT=${2:?ACT}; WIDE=${3:-0}; LIN=${4:-}
A=$RLBT_SETUP_EVAL; D=$RLBT_SCRATCH; ST=${NAME##*_step}
bash $A/a117_full_eval.sh $NAME $ACT
[ "$WIDE" != 1 ] || bash $A/a120_ext_eval.sh $NAME $ACT
if [ -n "$LIN" ]; then      # public arm: ACT=<LIN>/global_step_N/actor
  latest=$(cat $LIN/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)
  if [ "$ST" -lt "$latest" ] || [ "$ST" -ge 100 ]; then rm -rf "$(dirname $ACT)"; echo "[a153] deleted raw $(dirname $ACT)"; else echo "[a153] kept raw step $ST (latest $latest)"; fi
else                        # our stack: ACT=<keep_pm893_*>/<NAME>/actor (hard links); the lineage copy is removed by the training script's cleaner
  K=$(dirname $ACT); case "$K" in */keep_pm893_q*/pm893_q*) rm -rf "$K"; echo "[a153] deleted kept $K" ;; esac
fi
case "$NAME" in *pm893_q8_*) [ "$ST" -ge 100 ] || { rm -rf "$D/models/merged_${NAME}_step${ST}" && echo "[a153] deleted merged bf16 $NAME"; } ;; esac
echo "[a153] eval $NAME done (wide=$WIDE)"
