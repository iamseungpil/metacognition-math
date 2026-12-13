#!/bin/bash
# a234 (12-03): = a224_prep.sh with TG / P / MODEL from the environment (a224 hard-codes p893rd2) and mid via a234_data.py. Resumable.
#   first attempts by MODEL: k4 / 16384 tokens / seed 7 / select all -> mid -> box scores (BOXJ, default init model) -> pfx cuts.
# usage: MODEL=... TG=p893b0r P=/hdd_data/seungpil/scratch/data/p893b0r bash a234_prep.sh G
set -euo pipefail
G=${1:?group}; D=/hdd_data/seungpil/scratch; TG=${TG:-p893b0r}; P=${P:-$D/data/$TG}; M=${MODEL:-$D/models/merged_TdecayB0r_s3_step20_step20}
A=$D/analysis/u_checks_0925; PY=/hdd_data/seungpil/envs/verl09/bin/python
BJ=${BOXJ:-$D/models/Qwen3-4B-Instruct-2507}
cd /home/ubuntu/seungpil/metacognition-math
export TG P PROMPT_VARIANT=plain HF_HOME=$D/hf_home VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 TMPDIR=/hdd_data/seungpil/tmp
[ -s $P/${TG}_pool_$G.summary.json ] || MC_EAGER=0 $PY -m mc.pool --dataset parquet:$P/p893_src_$G.parquet --model_path $M --k 4 --max_tokens 16384 --seed 7 \
  --select all --out $P/${TG}_pool_$G.parquet
$PY $A/a234_data.py mid $G
BS=$D/eval/box_scores_${TG}_$G
[ -e $BS/DONE ] || { $PY -m mc.shift_check --boxes --only_selected --pool_texts $P/${TG}_mid_$G.texts.jsonl --model_path $BJ --out_dir $BS && touch $BS/DONE; }
[ -s $P/${TG}_pfx_$G.summary.json ] || $PY -m mc.pool --pfx_from $P/${TG}_mid_$G.texts.jsonl --commit_scores $BS/box_scores.jsonl \
  --probe_selection $D/eval/probe_commit_selection.json --val $D/data/math_val_plain.parquet --model_path $M --out $P/${TG}_pfx_$G.parquet
echo "[a234] prep $TG group $G done"
