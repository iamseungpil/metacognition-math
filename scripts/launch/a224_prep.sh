#!/bin/bash
# a224 (11-21): = a152_prep.sh for the round-refresh data (P=data/p893rd2, TG=p893rd2). Resumable.
#   first attempts: CURRENT policy (step-20 merged), k4 / 16384 tokens (a152: 8192) / seed 7 / select all -> mid -> box scores -> pfx cuts.
#   box scores (commit gate of mc.pool.pfx_commit_records) are read by BOXJ = the init model by default: COMMIT_A/B were fitted on init-model
#   w_ans; scored by the step-20 model only 1.4% of first boxes pass (p893r2, 11-19) vs 89% for init on its own pool.
# usage: bash a224_prep.sh G
set -euo pipefail
G=${1:?group}; TG=p893rd2; M=${MODEL:-/hdd_data/seungpil/scratch/models/merged_TdecayL30k100W20_s3_step20_step20}
D=/hdd_data/seungpil/scratch; P=$D/data/p893rd2; A=$D/analysis/u_checks_0925; PY=/hdd_data/seungpil/envs/verl09/bin/python
BJ=${BOXJ:-$D/models/Qwen3-4B-Instruct-2507}
cd /home/ubuntu/seungpil/metacognition-math
export PROMPT_VARIANT=plain HF_HOME=$D/hf_home VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 TMPDIR=/hdd_data/seungpil/tmp
[ -s $P/${TG}_pool_$G.summary.json ] || MC_EAGER=0 $PY -m mc.pool --dataset parquet:$P/p893_src_$G.parquet --model_path $M --k 4 --max_tokens 16384 --seed 7 \
  --select all --out $P/${TG}_pool_$G.parquet
$PY $A/a224_data.py mid $G
BS=$D/eval/box_scores_${TG}_$G
[ -e $BS/DONE ] || { $PY -m mc.shift_check --boxes --only_selected --pool_texts $P/${TG}_mid_$G.texts.jsonl --model_path $BJ --out_dir $BS && touch $BS/DONE; }
[ -s $P/${TG}_pfx_$G.summary.json ] || $PY -m mc.pool --pfx_from $P/${TG}_mid_$G.texts.jsonl --commit_scores $BS/box_scores.jsonl \
  --probe_selection $D/eval/probe_commit_selection.json --val $D/data/math_val_plain.parquet --model_path $M --out $P/${TG}_pfx_$G.parquet
echo "[a224] prep $TG group $G done"
