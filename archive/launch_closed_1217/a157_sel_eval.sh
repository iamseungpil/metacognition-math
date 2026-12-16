#!/bin/bash
# a157 (11-01): 체크포인트 고르기용 평가 — hdev(326문제, k4) + 2026 시험(AIME26·HMMT26, k16). 사용자 지시 «26년도 시험과 hdev 추가».
#   같은 표본 설정(a117·a120·a154 와 같음). 이미 있는 시험은 건너뜀. 사용: bash a157_sel_eval.sh NAME ACTOR_DIR(병합본 config.json 이면 그대로)
set -euo pipefail
NAME=${1:?NAME}; ACT=${2:?ACTOR_DIR}
cd /home/ubuntu/seungpil/metacognition-math
export PROMPT_VARIANT=${PROMPT_VARIANT:-plain} HF_HOME=/hdd_data/seungpil/scratch/hf_home HF_DATASETS_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 MC_EAGER=0 TMPDIR=/hdd_data/seungpil/tmp
PY=/hdd_data/seungpil/envs/verl09/bin/python; D=/hdd_data/seungpil/scratch; R=$D/eval
S="--temperature 0.7 --top_p 0.8 --top_k 20 --max_tokens 38912 --seed 11"
if [ -f $ACT/config.json ] && [ ! -f $ACT/model_world_size_1_rank_0.pt ]; then M=$ACT; else
  ST=${NAME##*_step}; G=$D/checkpoints/keep_hedge_m/$NAME/global_step_$ST; mkdir -p $G; ln -sfn $ACT $G/actor; M=$($PY -m mc.probe --merge_only $G/actor | tail -1); fi
[ -s $R/f_${NAME}_hdev/texts.jsonl ] || $PY $D/analysis/u_checks_0925/a79_gen_multi.py --protocol single --model_path $M --k 4 $S \
  --bench $R/f_${NAME}_hdev=parquet:$D/data/hdev_all.parquet
if [ ! -s $R/f_${NAME}_aime26/texts.jsonl ] || [ ! -s $R/f_${NAME}_hmmt26/texts.jsonl ]; then
  $PY $D/analysis/u_checks_0925/a79_gen_multi.py --protocol single --model_path $M --k 16 $S \
    --bench $R/f_${NAME}_aime26=hf:MathArena/aime_2026:train --bench $R/f_${NAME}_hmmt26=hf:MathArena/hmmt_feb_2026:train
fi
echo "[a157] sel eval $NAME done"
