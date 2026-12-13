#!/bin/bash
# a260 (12-10): guess-resolve eval-only check on f_TdecayB0r_s3_step20 guess-phrase rollouts. Same env/prompt as a232b.
set -uo pipefail
cd /home/ubuntu/seungpil/metacognition-math
export PROMPT_VARIANT=${PROMPT_VARIANT:-plain} HF_HOME=/hdd_data/seungpil/scratch/hf_home HF_DATASETS_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 TMPDIR=/hdd_data/seungpil/tmp
mkdir -p /hdd_data/seungpil/scratch/analysis/guess_resolve_1210
/hdd_data/seungpil/envs/verl09/bin/python scripts/launch/a260_guess_resolve.py "$@" 2>&1 | tee -a /hdd_data/seungpil/scratch/analysis/guess_resolve_1210/run.log
exit ${PIPESTATUS[0]}
