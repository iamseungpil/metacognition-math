#!/usr/bin/env bash
# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a117c_full_eval.sh (2026-11-09); only path lines differ (tests/check_copies.py).
. "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../env.sh"   # [paper_rlbt] all paths (RLBT_*)
# a117c (11-01): a117 와 같은 CLI·같은 산출물. 병합 후 AIME24·AIME25·HMMT25 를 엔진 1회 + generate 1회(1,440 요청)로 만든다.
# usage: bash a117c_full_eval.sh NAME ACTOR_DIR     (BENCH_OUT_ROOT/BENCH_LIMIT/BENCH_K/BENCH_MAXTOK 는 스모크용 덮어쓰기)
set -euo pipefail
NAME=${1:?NAME}; ACT=${2:?ACTOR_DIR}
cd "$RLBT_REPO"
export PROMPT_VARIANT=${PROMPT_VARIANT:-plain} HF_HOME=$RLBT_SCRATCH/hf_home HF_DATASETS_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 MC_EAGER=0 TMPDIR=$RLBT_TMP
PY=$RLBT_ENV_VERL09/bin/python; D=$RLBT_SCRATCH
S="--temperature 0.7 --top_p 0.8 --top_k 20 --max_tokens ${BENCH_MAXTOK:-38912} --seed 11"
ST=${NAME##*_step}; G=$D/checkpoints/keep_hedge_m/$NAME/global_step_$ST; mkdir -p $G; ln -sfn $ACT $G/actor
M=$($PY -m mc.probe --merge_only $G/actor | tail -1)
R=${BENCH_OUT_ROOT:-$D/eval}; L=${BENCH_LIMIT:-0}
$PY $RLBT_SETUP_EVAL/a79_gen_multi.py --protocol single --model_path $M --k ${BENCH_K:-16} --limit $L $S \
  --bench $R/f_${NAME}_aime24=hf:HuggingFaceH4/aime_2024:train \
  --bench $R/f_${NAME}_aime25=hf:math-ai/aime25:test \
  --bench $R/f_${NAME}_hmmt25=hf:MathArena/hmmt_feb_2025:train
echo "[a117] full eval $NAME done"
