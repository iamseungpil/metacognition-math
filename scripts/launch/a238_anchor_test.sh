#!/bin/bash
# a238 (12-04) paired anchor on 5 test sets: problem-only (existing k=16) vs after own wrong / own correct first attempt, base 4B, k=8.
# Generation = mc/probe.py --selection (unchanged), one call per condition; a shard with texts.jsonl is skipped (resumable).
# usage: bash a238_anchor_test.sh   (GPU from the queue). Output /hdd_data/seungpil/scratch/eval/anchor_b4_test/
set -uo pipefail
cd /home/ubuntu/seungpil/metacognition-math
export PROMPT_VARIANT=plain MC_THINK=0 HF_HOME=/hdd_data/seungpil/scratch/hf_home HF_DATASETS_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 MC_EAGER=0 TMPDIR=/hdd_data/seungpil/tmp
PY=/hdd_data/seungpil/envs/verl09/bin/python
M=/hdd_data/seungpil/scratch/models/Qwen3-4B-Instruct-2507
O=/hdd_data/seungpil/scratch/eval/anchor_b4_test
mkdir -p $O $TMPDIR
[ -s $O/sel/counts.json ] || $PY scripts/launch/a238_anchor_test.py build $O || exit 3
for s in wrong_0 right_0; do
  if [ -s $O/$s/texts.jsonl ]; then echo "[a238] $s already done"; continue; fi
  echo "[a238] $(date +%m-%d_%H:%M) start $s"
  $PY -m mc.probe --model_path $M --selection $O/sel/$s.json --out_dir $O/$s --k 8 --max_tokens 20480 --seed 11 \
    && echo "[a238] $(date +%m-%d_%H:%M) done $s" || { echo "[a238] $(date +%m-%d_%H:%M) FAILED $s"; exit 1; }
done
$PY scripts/launch/a238_anchor_test.py summary $O
echo "[a238] all done; du: $(du -sh $O | cut -f1)"
