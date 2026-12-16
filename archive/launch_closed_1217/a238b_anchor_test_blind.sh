#!/bin/bash
# a238b (12-04) fair problem-only arm (a') for a238: same 67 test problems, problem only, mc/probe.py (unchanged)
# T=1.0 top_p 1.0, cap 20,480, k=8, seed 11 = same sampler as a238 (b)/(c). Then merge a'/b/c -> summary_t1.json
# (merge skips if a238 b/c not done; rerun on CPU: $PY scripts/launch/a238b_anchor_test_blind.py merge $O).
# usage: bash a238b_anchor_test_blind.sh   (GPU from the queue). Output $O/blind_t1/ + $O/summary_t1.json
set -uo pipefail
cd /home/ubuntu/seungpil/metacognition-math
export PROMPT_VARIANT=plain MC_THINK=0 HF_HOME=/hdd_data/seungpil/scratch/hf_home HF_DATASETS_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 MC_EAGER=0 TMPDIR=/hdd_data/seungpil/tmp
PY=/hdd_data/seungpil/envs/verl09/bin/python
M=/hdd_data/seungpil/scratch/models/Qwen3-4B-Instruct-2507
O=/hdd_data/seungpil/scratch/eval/anchor_b4_test
B=$O/blind_t1
mkdir -p $B $TMPDIR
[ -s $B/sel/blind_0.json ] || $PY scripts/launch/a238b_anchor_test_blind.py build $O || exit 3
if [ -s $B/blind_0/texts.jsonl ]; then echo "[a238b] blind_0 already done"; else
  echo "[a238b] $(date +%m-%d_%H:%M) start blind_0"
  $PY -m mc.probe --model_path $M --selection $B/sel/blind_0.json --out_dir $B/blind_0 --k 8 --max_tokens 20480 --seed 11 \
    && echo "[a238b] $(date +%m-%d_%H:%M) done blind_0" || { echo "[a238b] $(date +%m-%d_%H:%M) FAILED blind_0"; exit 1; }
fi
$PY scripts/launch/a238b_anchor_test_blind.py merge $O
echo "[a238b] all done; du: $(du -sh $B | cut -f1)"
