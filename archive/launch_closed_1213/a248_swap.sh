#!/bin/bash
# a248 (12-05) swap test, evaluation only: continue the 6 cells of eval/swap_sel/selection.json (built by `a248_swap.py build`)
#   with one model, k=8, T=1.0, cap 20,480, seed 11 (same probe and settings as a241), then print the table.
# usage: bash a248_swap.sh NAME MODEL_DIR   (NAME = base | rlbt20 | cont60) -> eval/swap_NAME/ ; table -> eval/swap_sel/table.txt
set -uo pipefail
cd /home/ubuntu/seungpil/metacognition-math
export PROMPT_VARIANT=plain MC_THINK=0 HF_HOME=/hdd_data/seungpil/scratch/hf_home HF_DATASETS_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 MC_EAGER=0 TMPDIR=/hdd_data/seungpil/tmp
PY=/hdd_data/seungpil/envs/verl09/bin/python; D=/hdd_data/seungpil/scratch; NAME=$1; M=$2; O=$D/eval/swap_$NAME
S=$D/eval/swap_sel/selection.json
[ -s $S ] || { echo "[a248] no selection: $S" >&2; exit 3; }
ls $M/*safetensors* >/dev/null 2>&1 || { echo "[a248] no model: $M" >&2; exit 3; }
mkdir -p $O $TMPDIR
if [ -s $O/texts.jsonl ]; then echo "[a248] $NAME already done"; else
  $PY -m mc.probe --model_path $M --selection $S --out_dir $O --k 8 --max_tokens 20480 --seed 11 || { echo "[a248] FAILED $NAME"; exit 1; }
fi
$PY scripts/launch/a248_swap.py agg
du -sh $O
