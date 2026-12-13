#!/bin/bash
# a237 (12-04) anchor: blind vs wrong-first vs correct-first solve rate, base Qwen3-4B-Instruct-2507, T=1.0, k=8.
# Generation = mc/probe.py --selection (unchanged), one call per shard; a shard with texts.jsonl is skipped (resumable).
# usage: bash a237_anchor.sh   (GPU from the queue via CUDA_VISIBLE_DEVICES). Output /hdd_data/seungpil/scratch/eval/anchor_b4/
set -uo pipefail
cd /home/ubuntu/seungpil/metacognition-math
export PROMPT_VARIANT=plain MC_THINK=0 HF_HOME=/hdd_data/seungpil/scratch/hf_home HF_DATASETS_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 MC_EAGER=0 TMPDIR=/hdd_data/seungpil/tmp
PY=/hdd_data/seungpil/envs/verl09/bin/python
M=/hdd_data/seungpil/scratch/models/Qwen3-4B-Instruct-2507
O=/hdd_data/seungpil/scratch/eval/anchor_b4
mkdir -p $O $TMPDIR
[ -s $O/sel/counts.json ] || $PY scripts/launch/a237_anchor.py build $O || exit 3
for f in $O/sel/blind_*.json $O/sel/wrong_*.json $O/sel/right_*.json; do
  s=$(basename $f .json)
  if [ -s $O/$s/texts.jsonl ]; then echo "[a237] $s already done"; continue; fi
  case $s in blind_*) MT=38912 ;; *) MT=20480 ;; esac
  echo "[a237] $(date +%m-%d_%H:%M) start $s (max_tokens $MT)"
  $PY -m mc.probe --model_path $M --selection $f --out_dir $O/$s --k 8 --max_tokens $MT --seed 11 \
    && echo "[a237] $(date +%m-%d_%H:%M) done $s" || { echo "[a237] $(date +%m-%d_%H:%M) FAILED $s"; exit 1; }
done
$PY scripts/launch/a237_anchor.py summary $O
echo "[a237] all done; du: $(du -sh $O | cut -f1)"
