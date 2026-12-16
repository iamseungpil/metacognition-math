#!/bin/bash
# a141 (10-31): Pair-SFT for Qwen3-1.7B = a134_pair_shared.sh recipe (a84 `pair`; lr 1e-5, bs 64, AdamW wd .01, warmup 3% cosine, clip 1.0; epochs 3.51 over unique pairs)
#   with the 1.7B rows: route parquet mc_pfx_commit_dapo17_*_long9000_route, problems = those of q17_B_train.parquet (= the B set = the RL baselines set), pool = dapo17_pool_*.
#   Data -> checkpoints/q17_pairshr_s$SEED/data.jsonl (built by a141_pair_data.py if missing) -> a84_sft_train.py -> models/q17_pairshr_s$SEED -> a117_full_eval.sh (AIME24/25/HMMT25 avg@16).
#   Override the problem set: PAIR_UIDS_FROM=<parquet with extra_info.problem_uid> (default q17_B_train, 10-31 coordinator rule: every method uses the B-set problems). 4B script a134_pair_shared.sh is untouched.
# usage: SEED=3 bash a141_pair_q17.sh   (data seed = SEED*100+1, as a134; submit through the GPU queue only)
set -euo pipefail
cd /home/ubuntu/seungpil/metacognition-math
export PROMPT_VARIANT=plain HF_HOME=/hdd_data/seungpil/scratch/hf_home VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 MC_EAGER=0 TOKENIZERS_PARALLELISM=false TMPDIR=/hdd_data/seungpil/tmp
PY=/hdd_data/seungpil/envs/verl09/bin/python; D=/hdd_data/seungpil/scratch; A=$D/analysis/u_checks_0925
SD=${SEED:?}; M0=${M0:-$D/models/Qwen3-1.7B}; W=$D/checkpoints/q17_pairshr_s$SD; FINAL=$D/models/q17_pairshr_s$SD
mkdir -p $W /hdd_data/seungpil/tmp; df -h /hdd_data | tail -1
[ -s $W/data.jsonl ] || $PY $A/a141_pair_data.py --tg dapo17 --model $M0 --route $D/data/mc_pfx_commit_dapo17_screen_plain_long9000_route.parquet \
  --uids_from ${PAIR_UIDS_FROM:-$D/data/q17_B_train.parquet} --seed $((SD * 100 + 1)) --out $W/data.jsonl
$PY $A/a84_sft_train.py --data $W/data.jsonl --model $M0 --out $FINAL --bs 64 --lr 1e-5 --seed $SD
cp -f $FINAL/train_log.jsonl $W/train_log.jsonl
ST=$(python3 -c "import json;print(json.load(open('$FINAL/TRAIN_DONE'))['steps'])")
NAME=q17_pairshr_s${SD}_step$ST
ln -sfn $FINAL $D/models/merged_${NAME}_step$ST          # a117_full_eval -> merged_model(): existing merged dir is reused, no FSDP merge
bash $A/a117_full_eval.sh $NAME $FINAL
du -sh $W $FINAL
echo "[a141] q17 pair-shared s$SD done -> eval/f_${NAME}_{aime24,aime25,hmmt25}"
