#!/bin/bash
# a176 (11-06): THINKING-mode eval = a153_eval.sh (contests a117c; WIDE=1 adds a120 MATH-500/MATH L5/MMLU-Pro/hdev) with MC_THINK=1; same args.
#   Extra: Qwen3-8B thinking (pm893_q8k_*) merged bf16 copies of steps < 100 are deleted afterwards (16 GB each; texts stay in eval/) - run sel_ (a157) BEFORE this job.
set -euo pipefail
export MC_THINK=1
NAME=${1:?NAME}; D=/hdd_data/seungpil/scratch; ST=${NAME##*_step}
bash /hdd_data/seungpil/scratch/analysis/u_checks_0925/a153_eval.sh "$@"
case "$NAME" in *pm893_q8k_*) [ "$ST" -ge 100 ] 2>/dev/null || { rm -rf "$D/models/merged_${NAME}_step${ST}" && echo "[a176] deleted merged bf16 $NAME"; } ;; esac
