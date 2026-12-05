#!/bin/bash
# a152 (10-31): per-group data job (GPU) for the 893-problem design: [pool k4/8192/seed 7 if no pool yet] -> mid (all problems selected) -> box scores -> pfx cuts.
#   = scripts/remote/a77_dapo.sh pool|prep with the same commands; only the problem set (p893_src_g) and the mid rule (no 1-3-of-4 filter) differ.  Resumable (finished steps skipped).
# usage: TG=p893q8 MODEL=/hdd_data/seungpil/scratch/models/Qwen3-8B bash a152_prep.sh G
set -euo pipefail
G=${1:?group}; TG=${TG:?TG}; M=${MODEL:?MODEL}
D=/hdd_data/seungpil/scratch; P=$D/data/p893; A=$D/analysis/u_checks_0925; PY=/hdd_data/seungpil/envs/verl09/bin/python
cd /home/ubuntu/seungpil/metacognition-math
export PROMPT_VARIANT=plain HF_HOME=$D/hf_home VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 TMPDIR=/hdd_data/seungpil/tmp
[ -s $P/${TG}_pool_$G.summary.json ] || MC_EAGER=0 $PY -m mc.pool --dataset parquet:$P/p893_src_$G.parquet --model_path $M --k 4 --max_tokens 8192 --seed 7 \
  --select all --out $P/${TG}_pool_$G.parquet
$PY $A/a152_data.py mid $TG $G
BS=$D/eval/box_scores_${TG}_$G
[ -e $BS/DONE ] || { $PY -m mc.shift_check --boxes --only_selected --pool_texts $P/${TG}_mid_$G.texts.jsonl --model_path $M --out_dir $BS && touch $BS/DONE; }
[ -s $P/${TG}_pfx_$G.summary.json ] || $PY -m mc.pool --pfx_from $P/${TG}_mid_$G.texts.jsonl --commit_scores $BS/box_scores.jsonl \
  --probe_selection $D/eval/probe_commit_selection.json --val $D/data/math_val_plain.parquet --model_path $M --out $P/${TG}_pfx_$G.parquet
echo "[a152] prep $TG group $G done"
