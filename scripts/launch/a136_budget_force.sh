#!/usr/bin/env bash
# a136 (10-29): 예산 강제 대조(바탕 모델 + "Wait" 이어쓰기, 목표 ~14k 토큰). 평가 전용. usage: [SMOKE=1] [NAME=..] [MIN_TOK=..] [MAX_WAITS=..] bash a136_budget_force.sh
# 출력 eval/f_bforce_base_<aime24|aime25|hmmt25> (SMOKE=1 → f_bforce_smoke_*). 환경은 a117 과 같다(verl09).
set -euo pipefail
cd /home/ubuntu/seungpil/metacognition-math
export PROMPT_VARIANT=plain HF_HOME=/hdd_data/seungpil/scratch/hf_home HF_DATASETS_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 MC_EAGER=0 TMPDIR=/hdd_data/seungpil/tmp
PY=/hdd_data/seungpil/envs/verl09/bin/python
df -h / | tail -1
exec $PY /hdd_data/seungpil/scratch/analysis/u_checks_0925/a136_budget_force.py "$@"
