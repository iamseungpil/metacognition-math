#!/usr/bin/env bash
# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a154_eval2026.sh (2026-11-09); only path lines differ (tests/check_copies.py).
. "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../env.sh"   # [paper_rlbt] all paths (RLBT_*)
# a154 (10-31): 깨끗한 시험 AIME 2026 · HMMT 2026(2월) 평가 — a117 과 같은 규약(k16, T .7, top-p .8, top-k 20, 38,912, seed 11). usage: bash a154_eval2026.sh NAME ACTOR_OR_MODEL_DIR
set -euo pipefail
NAME=${1:?NAME}; ACT=${2:?DIR}
cd "$RLBT_REPO"
export PROMPT_VARIANT=${PROMPT_VARIANT:-plain} HF_HOME=$RLBT_SCRATCH/hf_home HF_DATASETS_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 MC_EAGER=0 TMPDIR=$RLBT_TMP
PY=$RLBT_ENV_VERL09/bin/python; D=$RLBT_SCRATCH
S="--temperature 0.7 --top_p 0.8 --top_k 20 --max_tokens 38912 --seed 11"
if [ -f $ACT/config.json ] && [ ! -f $ACT/model_world_size_1_rank_0.pt ]; then M=$ACT; else
  ST=${NAME##*_step}; G=$D/checkpoints/keep_hedge_m/$NAME/global_step_$ST; mkdir -p $G; ln -sfn $ACT $G/actor; M=$($PY -m mc.probe --merge_only $G/actor | tail -1); fi
for t in aime26:MathArena/aime_2026:train hmmt26:MathArena/hmmt_feb_2026:train; do
  o=$D/eval/f_${NAME}_${t%%:*}; r=${t#*:}
  [ -s $o/texts.jsonl ] || $PY $RLBT_SETUP_EVAL/a79_gen.py --protocol single --model_path $M --dataset hf:${r} --k 16 $S --out_dir $o
done
echo "[a154] 2026 eval $NAME done"
