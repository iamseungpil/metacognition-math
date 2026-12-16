#!/bin/bash
# a243 (12-04) anchor on all 153 test problems for the untrained thinking Qwen3-1.7B (MN=q17k) or Qwen3-8B (MN=q8k).
# = a238 + a238b + a239 for the 4B, in one job, with the same selection code (a243_anchor_size.py swaps only constants) and the same
# sampler (mc/probe.py --selection: T=1.0 top_p 1.0, continuation cap 20,480, seed 11; k=8, all-right a' k=32).
# Differences from the 4B, both forced by the model: MC_THINK=1 (the models were evaluated and trained in thinking mode);
# MC_PREFIX_BUDGET=18432 -> max_model_len 40,960 (= position limit). A first attempt longer than ~20k tokens gets its continuation cut by the
# window (same as the RL runs' CTX_POLICY=cutresp); the trunc fields in the summaries show how often.
# Waits (sleep loop) until the 5 base k=16 evals eval/f_<MN>_base_<set>/summary.json exist. Each shard with texts.jsonl is skipped (resumable).
# usage: bash a243_anchor_size.sh MN   (GPU from the queue). Output /hdd_data/seungpil/scratch/eval/anchor_<MN>_all/{mixed,all}
set -uo pipefail
MN=${1:?MN q17k|q8k}
case $MN in q17k) M=/hdd_data/seungpil/scratch/models/Qwen3-1.7B ;; q8k) M=/hdd_data/seungpil/scratch/models/Qwen3-8B ;; *) exit 2 ;; esac
cd /home/ubuntu/seungpil/metacognition-math
export PROMPT_VARIANT=plain MC_THINK=1 MC_PREFIX_BUDGET=18432 HF_HOME=/hdd_data/seungpil/scratch/hf_home HF_DATASETS_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 MC_EAGER=0 TMPDIR=/hdd_data/seungpil/tmp
PY=/hdd_data/seungpil/envs/verl09/bin/python
O=/hdd_data/seungpil/scratch/eval/anchor_${MN}_all
S="scripts/launch/a243_anchor_size.py $MN"
mkdir -p $O $TMPDIR
for s in aime24 aime25 hmmt25 aime26 hmmt26; do
  until [ -s /hdd_data/seungpil/scratch/eval/f_${MN}_base_$s/summary.json ]; do echo "[a243] waiting for f_${MN}_base_$s"; sleep 600; done
done
run() {  # dir k
  if [ -s $1/texts.jsonl ]; then echo "[a243] $1 already done"; return 0; fi
  echo "[a243] $(date +%m-%d_%H:%M) start $1 (k=$2)"
  $PY -m mc.probe --model_path $M --selection $(dirname $1)/sel/$(basename $1).json --out_dir $1 --k $2 --max_tokens 20480 --seed 11 \
    && echo "[a243] $(date +%m-%d_%H:%M) done $1" || { echo "[a243] $(date +%m-%d_%H:%M) FAILED $1"; exit 1; }
}
[ -s $O/mixed/blind_t1/sel/blind_0.json ] || $PY $S prep_mixed $O || exit 3
run $O/mixed/wrong_0 8
run $O/mixed/right_0 8
run $O/mixed/blind_t1/blind_0 8
[ -s $O/all/sel/build_info.json ] || $PY $S build_all $O || exit 3
run $O/all/blind_new 8
run $O/all/blind_allright 32
[ -s $O/all/sel/wrong_new.json ] || $PY $S pickb $O || exit 3
run $O/all/wrong_new 8
run $O/all/right_new 8
$PY $S summary $O
echo "[a243] all done; du: $(du -sh $O | cut -f1)"
