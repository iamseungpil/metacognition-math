#!/bin/bash
# a263 (12-10): coding-track pool + base first attempts (k=4, 8k). usage: a263_code_pool.sh --build|--dry|--summarize|SHARD_INDEX
set -uo pipefail
cd /home/ubuntu/seungpil/metacognition-math
set -a; source /home/ubuntu/seungpil/.env; set +a
export HF_HOME=/hdd_data/seungpil/scratch/hf_home HF_DATASETS_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 TMPDIR=/hdd_data/seungpil/tmp
O=/hdd_data/seungpil/scratch/data/code_pool; mkdir -p $O/gen /hdd_data/seungpil/tmp/codepool
U=$(df --output=pcent /hdd_data | tail -1 | tr -dc 0-9)
[ "$U" -lt 85 ] || { echo "[a263] /hdd_data at ${U}% >= 85%, abort" | tee -a $O/gen/run.log; exit 4; }
case ${1:?arg} in --build|--dry|--summarize) A=$1 ;; [0-9]*) A="--shard $1 --nshards 4" ;; *) echo "bad arg $1"; exit 2 ;; esac
echo "[a263] $(date +%m-%d_%H:%M) start $A gpu=${CUDA_VISIBLE_DEVICES:-?}" | tee -a $O/gen/run.log
/hdd_data/seungpil/envs/verl09/bin/python scripts/launch/a263_code_pool.py $A 2>&1 | grep --line-buffered -v -E "Processed prompts|it/s\]" | tee -a $O/gen/run.log
rc=${PIPESTATUS[0]}
[ $rc -eq 0 ] || echo "[a263] $(date +%m-%d_%H:%M) FAILED $A rc=$rc" | tee -a $O/gen/run.log
exit $rc
