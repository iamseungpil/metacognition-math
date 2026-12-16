#!/bin/bash
# a141 (10-31): disk-saving eval wrapper for Qwen3-8B checkpoints (raw fp32 FSDP step = ~33 GB, merged bf16 = 16 GB).
#   usage: bash a141_eval_q8.sh NAME ACT_DIR [WIDE=0|1] [LINEAGE_DIR]   NAME ends in _step<N>
#   1) a117_full_eval.sh (AIME24/25/HMMT25 avg@16)  2) if WIDE=1 a120_ext_eval.sh (MATH-500 · MATH L5 · MMLU-Pro · hdev k4)  -- same merged model, same settings as the 4B/1.7B evals.
#   3) only after both succeeded: delete the raw step copy (our stack: dirname of ACT_DIR = keep_q8/<NAME>; public: ACT_DIR's step dir) IF it is not the lineage's latest step
#      (resume state) or the final step 100; the merged bf16 model stays (models/merged_<NAME>_step<N>).
set -euo pipefail
NAME=${1:?NAME}; ACT=${2:?ACT}; WIDE=${3:-0}; LIN=${4:-}
A=/hdd_data/seungpil/scratch/analysis/u_checks_0925; ST=${NAME##*_step}
bash $A/a117_full_eval.sh $NAME $ACT
[ "$WIDE" != 1 ] || bash $A/a120_ext_eval.sh $NAME $ACT
if [ -n "$LIN" ]; then      # public arm: ACT=<LIN>/global_step_N/actor
  latest=$(cat $LIN/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)
  if [ "$ST" -lt "$latest" ] || [ "$ST" -ge 100 ]; then rm -rf "$(dirname $ACT)"; echo "[a141] deleted raw $(dirname $ACT)"; else echo "[a141] kept raw step $ST (latest $latest)"; fi
else                        # our stack: ACT=<keep_q8>/<NAME>/actor (hard links); the lineage copy is removed by the training script's cleaner
  K=$(dirname $ACT); case "$K" in */keep_q8/q8_*) rm -rf "$K"; echo "[a141] deleted kept $K" ;; esac
fi
echo "[a141] eval $NAME done (wide=$WIDE)"
