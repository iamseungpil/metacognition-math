#!/bin/bash
# a241 (12-04) recovery after a planted first attempt, same inputs for every model:
#   the base model's stored first attempts on the 5 test sets (wrong: 67 + 60 problems, correct: 67 + 32 problems; selections of a238 / a239).
# usage: bash a241_recover.sh NAME   (NAME = dir under checkpoints/keep_hedge_m, e.g. pub_r20kw_rlrt_s3_step60) -> eval/recover_NAME/
set -uo pipefail
cd /home/ubuntu/seungpil/metacognition-math
export PROMPT_VARIANT=plain MC_THINK=0 HF_HOME=/hdd_data/seungpil/scratch/hf_home HF_DATASETS_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 MC_EAGER=0 TMPDIR=/hdd_data/seungpil/tmp
PY=/hdd_data/seungpil/envs/verl09/bin/python; D=/hdd_data/seungpil/scratch; NAME=$1; O=$D/eval/recover_$NAME
A=$(ls -d $D/checkpoints/keep_hedge_m/$NAME/global_step_*/actor | head -1) || exit 3
M=$(flock $D/checkpoints/keep_hedge_m/$NAME.lock $PY -m mc.probe --merge_only $A | tail -1)
ls $M/*safetensors* >/dev/null 2>&1 || { echo "[a241] no model: $M" >&2; exit 3; }
mkdir -p $O $TMPDIR
for p in anchor_b4_test/sel/wrong_0:wrong_67 anchor_b4_all/sel/wrong_new:wrong_new anchor_b4_test/sel/right_0:right_67 anchor_b4_all/sel/right_new:right_new; do
  s=${p%%:*}; t=${p##*:}
  [ -s $O/$t/texts.jsonl ] && { echo "[a241] $t already done"; continue; }
  $PY -m mc.probe --model_path $M --selection $D/eval/$s.json --out_dir $O/$t --k 8 --max_tokens 20480 --seed 11 || { echo "[a241] FAILED $t"; exit 1; }
done
$PY scripts/launch/a241_recover.py $O
