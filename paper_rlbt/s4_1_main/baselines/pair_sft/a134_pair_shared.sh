#!/bin/bash
# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a134_pair_shared.sh (2026-11-09); only path lines differ (tests/check_copies.py).
. "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../../env.sh"   # [paper_rlbt] all paths (RLBT_*)
# a134 (10-29): Pair-SFT on the SHARED 893 problems (a84 `pair` recipe; data = a134_pair_shared_data.py) -> train (a84_sft_train.py,
#   lr 1e-5, bs 64, AdamW wd .01, warmup 3% cosine, clip 1.0; steps from data summary = same epochs as a84) -> a117_full_eval.sh (AIME24/25/HMMT25 avg@16).
# usage: SEED=3 bash a134_pair_shared.sh      (data seed = SEED*100+1, as a84)
set -euo pipefail
cd "$RLBT_REPO"
export PROMPT_VARIANT=plain HF_HOME=$RLBT_SCRATCH/hf_home VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 MC_EAGER=0 TOKENIZERS_PARALLELISM=false TMPDIR=$RLBT_TMP
PY=$RLBT_ENV_VERL09/bin/python; D=$RLBT_SCRATCH; A=$RLBT_PAIR_SFT
SD=${SEED:?}; M0=$D/models/Qwen3-4B-Instruct-2507; W=$D/checkpoints/pairshr_s$SD; FINAL=$D/models/pairshr_s$SD
mkdir -p $W $RLBT_TMP; df -h "$RLBT_ROOT" | tail -1
[ -s $W/data.jsonl ] || $PY $RLBT_SETUP_DATA/a134_pair_shared_data.py --seed $((SD * 100 + 1)) --out $W/data.jsonl
$PY $A/a84_sft_train.py --data $W/data.jsonl --model $M0 --out $FINAL --bs 64 --lr 1e-5 --seed $SD
cp -f $FINAL/train_log.jsonl $W/train_log.jsonl
ST=$(python3 -c "import json;print(json.load(open('$FINAL/TRAIN_DONE'))['steps'])")
NAME=pairshr_s${SD}_step$ST
ln -sfn $FINAL $D/models/merged_${NAME}_step$ST          # a117_full_eval -> merged_model(): existing merged dir is reused, no FSDP merge
bash $RLBT_SETUP_EVAL/a117_full_eval.sh $NAME $FINAL
du -sh $W $FINAL
echo "[a134] pair-shared s$SD done -> eval/f_${NAME}_{aime24,aime25,hmmt25}"
