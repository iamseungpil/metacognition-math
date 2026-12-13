#!/bin/bash
# a262 (12-10): code transfer probe (LiveCodeBench v6 delta), eval-only. usage: a262_code_probe.sh base|rlbt|rlrt|--dry|--summarize
set -uo pipefail
cd /home/ubuntu/seungpil/metacognition-math
set -a; source /home/ubuntu/seungpil/.env; set +a
export HF_HOME=/hdd_data/seungpil/scratch/hf_home HF_DATASETS_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 TMPDIR=/hdd_data/seungpil/tmp
O=/hdd_data/seungpil/scratch/analysis/code_probe_1210; mkdir -p $O /hdd_data/seungpil/tmp/codeprobe
U=$(df --output=pcent /hdd_data | tail -1 | tr -dc 0-9)
[ "$U" -lt 85 ] || { echo "[a262] /hdd_data at ${U}% >= 85%, abort" | tee -a $O/run.log; exit 4; }
case ${1:?arg} in --dry|--summarize) A=$1 ;; *) A="--model $1" ;; esac
echo "[a262] $(date +%m-%d_%H:%M) start $A gpu=${CUDA_VISIBLE_DEVICES:-?}" | tee -a $O/run.log
/hdd_data/seungpil/envs/verl09/bin/python scripts/launch/a262_code_probe.py $A 2>&1 | grep --line-buffered -v -E "Processed prompts|it/s\]" | tee -a $O/run.log
rc=${PIPESTATUS[0]}
[ $rc -eq 0 ] || echo "[a262] $(date +%m-%d_%H:%M) FAILED $A rc=$rc" | tee -a $O/run.log
exit $rc
