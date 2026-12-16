#!/usr/bin/env bash
# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a120_ext_eval.sh (2026-11-09); only path lines differ (tests/check_copies.py).
. "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../env.sh"   # [paper_rlbt] all paths (RLBT_*)
# a120 (10-28): keep_hedge 판의 쉬운·다른 과목 평가 — MATH-500 · MATH L5 · MMLU-Pro · hdev, k=4 (기준선은 k16/8; 평균은 같은 값을 추정)
# 같은 생성 설정(온도 .7 · top-p .8 · top-k 20 · 38,912 · seed 11). 출력 eval/f_<NAME>_<bench>. usage: bash a120_ext_eval.sh NAME ACTOR_DIR
set -euo pipefail
NAME=${1:?NAME}; ACT=${2:?ACTOR_DIR}
cd "$RLBT_REPO"
export PROMPT_VARIANT=${PROMPT_VARIANT:-plain} HF_HOME=$RLBT_SCRATCH/hf_home HF_DATASETS_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 MC_EAGER=0 TMPDIR=$RLBT_TMP
PY=$RLBT_ENV_VERL09/bin/python; D=$RLBT_SCRATCH
S="--temperature 0.7 --top_p 0.8 --top_k 20 --max_tokens 38912 --seed 11"
ST=${NAME##*_step}; G=$D/checkpoints/keep_hedge_m/$NAME/global_step_$ST; mkdir -p $G; ln -sfn $ACT $G/actor
M=$($PY -m mc.probe --merge_only $G/actor | tail -1)
for b in math500:hf:HuggingFaceH4/MATH-500:test mathl5:parquet:$D/data/eval_extra_mathl5.parquet mmlupro:parquet:$D/data/eval_extra_mmlupro.parquet hdev:parquet:$D/data/hdev_all.parquet; do
  tag=${b%%:*}; ds=${b#*:}; o=$D/eval/f_${NAME}_${tag}
  [ -s $o/texts.jsonl ] || $PY $RLBT_SETUP_EVAL/a79_gen.py --protocol single --model_path $M --dataset $ds --k 4 $S --out_dir $o
done
echo "[a120] ext eval $NAME done"
