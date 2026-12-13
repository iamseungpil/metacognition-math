#!/bin/bash
# a248b (12-06 fix): merge the continued-continuation model (global step 60 = Q2A_toff7k_s3_step40) and run the swap test on it.
# mc.rollout.merged_model needs <lineage>/global_step_N/actor, so a symlink tree gives the kept actor that shape.
set -uo pipefail
cd /home/ubuntu/seungpil/metacognition-math
export PROMPT_VARIANT=plain MC_THINK=0 HF_HOME=/hdd_data/seungpil/scratch/hf_home HF_DATASETS_OFFLINE=1 TMPDIR=/hdd_data/seungpil/tmp
PY=/hdd_data/seungpil/envs/verl09/bin/python; D=/hdd_data/seungpil/scratch
T=$D/checkpoints/keep_hedge_links/Q2A_toff7k_s3/global_step_40; mkdir -p $T
ln -sfn $D/checkpoints/keep_hedge/Q2A_toff7k_s3_step40/actor $T/actor
M=$(flock $D/checkpoints/keep_hedge/Q2A_toff7k_s3_step40.lock $PY -m mc.probe --merge_only $T/actor | tail -1)
ls $M/*safetensors* >/dev/null 2>&1 || { echo "[a248b] no model: $M" >&2; exit 3; }
exec bash /home/ubuntu/seungpil/metacognition-math/scripts/launch/a248_swap.sh cont60 $M
