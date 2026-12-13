#!/bin/bash
# a261 (12-10): internal signal (entropy / surprisal) at forks of wrong samples; base vs trained, teacher-forced. Same env/prompt as a259.
set -uo pipefail
cd /home/ubuntu/seungpil/metacognition-math
export PROMPT_VARIANT=${PROMPT_VARIANT:-plain} HF_HOME=/hdd_data/seungpil/scratch/hf_home HF_DATASETS_OFFLINE=1 TMPDIR=/hdd_data/seungpil/tmp
mkdir -p /hdd_data/seungpil/scratch/analysis/fork_signal_1210
/hdd_data/seungpil/envs/verl09/bin/python scripts/launch/a261_fork_signal.py "$@" 2>&1 | tee -a /hdd_data/seungpil/scratch/analysis/fork_signal_1210/run.log
exit ${PIPESTATUS[0]}
