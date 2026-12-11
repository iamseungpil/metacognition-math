#!/bin/bash
# a176 (11-06): THINKING-mode per-group GPU job = a153_prep.sh without the cut (the cut needs the threshold from all four groups: a176_data.py thr/cut, CPU):
#   mid (a152 rule) -> box scores (mc.shift_check --boxes, MC_THINK=1 heads). Resumable. usage: MN=q17k|q8k MODEL=... bash a176_prep.sh G
set -euo pipefail
G=${1:?group}; MN=${MN:?MN}; M=${MODEL:?MODEL}; TG=pm893$MN
D=/hdd_data/seungpil/scratch; P=$D/data/pm893/$MN; A=$D/analysis/u_checks_0925; PY=/hdd_data/seungpil/envs/verl09/bin/python
cd /home/ubuntu/seungpil/metacognition-math
export MC_THINK=1 MC_TREE_MAX=40960 PROMPT_VARIANT=plain HF_HOME=$D/hf_home VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 TMPDIR=/hdd_data/seungpil/tmp   # MC_TREE_MAX: one prefix forward per tree (thinking trees exceed 16,384)
[ -s $P/${TG}_pool_$G.summary.json ] || { echo "[a176] pool file missing: $P/${TG}_pool_$G.* (a176_data.py select $MN)" >&2; exit 3; }
[ -s $P/${TG}_mid_$G.texts.jsonl ] || $PY $A/a176_data.py mid $MN $G
BS=$D/eval/box_scores_${TG}_$G
[ -e $BS/DONE ] || { $PY -m mc.shift_check --boxes --only_selected --pool_texts $P/${TG}_mid_$G.texts.jsonl --model_path $M --out_dir $BS && touch $BS/DONE; }
echo "[a176] box scores $TG group $G done"
