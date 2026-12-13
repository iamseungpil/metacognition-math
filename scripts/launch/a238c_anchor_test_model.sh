#!/bin/bash
# a238c (12-04) same 67 test problems and same stored first attempts as a238, continued by a trained model.
# usage: bash a238c_anchor_test_model.sh TAG MODEL_PATH   -> /hdd_data/seungpil/scratch/eval/anchor_${TAG}_test/
set -uo pipefail
cd /home/ubuntu/seungpil/metacognition-math
export PROMPT_VARIANT=plain MC_THINK=0 HF_HOME=/hdd_data/seungpil/scratch/hf_home HF_DATASETS_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 MC_EAGER=0 TMPDIR=/hdd_data/seungpil/tmp
PY=/hdd_data/seungpil/envs/verl09/bin/python
TAG=$1; M=$2; B=/hdd_data/seungpil/scratch/eval/anchor_b4_test; O=/hdd_data/seungpil/scratch/eval/anchor_${TAG}_test
if [ ! -s $M/model.safetensors ]; then  # raw FSDP actor dir: merge once, same way as a232b
  D=/hdd_data/seungpil/scratch; NAME=$(basename $(dirname $M)); ST=${NAME##*_step}; G=$D/checkpoints/keep_hedge_m/$NAME/global_step_$ST; mkdir -p $G; ln -sfn $M $G/actor
  M=$(flock $D/checkpoints/keep_hedge_m/$NAME.lock $PY -m mc.probe --merge_only $G/actor | tail -1)
fi
ls $M/*safetensors* >/dev/null 2>&1 || { echo "[a238c] no model: $M" >&2; exit 3; }
mkdir -p $O $TMPDIR; [ -d $O/sel ] || cp -r $B/sel $O/sel
for s in wrong_0 right_0; do
  [ -s $O/$s/texts.jsonl ] && { echo "[a238c] $s already done"; continue; }
  $PY -m mc.probe --model_path $M --selection $O/sel/$s.json --out_dir $O/$s --k 8 --max_tokens 20480 --seed 11 || { echo "[a238c] FAILED $s"; exit 1; }
done
$PY scripts/launch/a238_anchor_test.py summary $O
