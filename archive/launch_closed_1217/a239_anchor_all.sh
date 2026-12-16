#!/bin/bash
# a239 (12-04) anchor on ALL 153 test problems: adds a'/b/c for the 86 problems a238/a238b left out (reuses their 67-problem runs).
# mc/probe.py --selection (unchanged) T=1.0 top_p 1.0 cap 20,480 seed 11; k=8, all-right a' k=32 (its wrong samples give b).
# Each shard with texts.jsonl is skipped (resumable). Output /hdd_data/seungpil/scratch/eval/anchor_b4_all/
set -uo pipefail
cd /home/ubuntu/seungpil/metacognition-math
export PROMPT_VARIANT=plain MC_THINK=0 HF_HOME=/hdd_data/seungpil/scratch/hf_home HF_DATASETS_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 MC_EAGER=0 TMPDIR=/hdd_data/seungpil/tmp
PY=/hdd_data/seungpil/envs/verl09/bin/python
M=/hdd_data/seungpil/scratch/models/Qwen3-4B-Instruct-2507
O=/hdd_data/seungpil/scratch/eval/anchor_b4_all
S=scripts/launch/a239_anchor_all.py
mkdir -p $O $TMPDIR
run() {  # name k
  if [ -s $O/$1/texts.jsonl ]; then echo "[a239] $1 already done"; return 0; fi
  echo "[a239] $(date +%m-%d_%H:%M) start $1 (k=$2)"
  $PY -m mc.probe --model_path $M --selection $O/sel/$1.json --out_dir $O/$1 --k $2 --max_tokens 20480 --seed 11 \
    && echo "[a239] $(date +%m-%d_%H:%M) done $1" || { echo "[a239] $(date +%m-%d_%H:%M) FAILED $1"; exit 1; }
}
[ -s $O/sel/build_info.json ] || $PY $S build $O || exit 3
run blind_new 8
run blind_allright 32
[ -s $O/sel/wrong_new.json ] || $PY $S pickb $O || exit 3
run wrong_new 8
run right_new 8
$PY $S summary $O
echo "[a239] all done; du: $(du -sh $O | cut -f1)"
