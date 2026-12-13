#!/bin/bash
# a264 (12-11): long-horizon eval-only probe (R-HORIZON rh + LongCoT-mini lc). usage: a264_long_eval.sh rh|lc MODEL | --dry | --summarize
# MODEL: base rlbt_s3 rlbt_s5 rlbt_s7 gate_s3 rlrt_s3. Outputs /hdd_data/seungpil/scratch/analysis/long_eval_1211/{rh,lc}/MODEL/
set -uo pipefail
cd /home/ubuntu/seungpil/metacognition-math
set -a; source /home/ubuntu/seungpil/.env; set +a
unset GEMINI_API_KEY GOOGLE_API_KEY OPENAI_API_KEY ANTHROPIC_API_KEY
export HF_HOME=/hdd_data/seungpil/scratch/hf_home HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 TMPDIR=/hdd_data/seungpil/tmp
O=/hdd_data/seungpil/scratch/analysis/long_eval_1211; mkdir -p $O /hdd_data/seungpil/tmp/long_eval
U=$(df --output=pcent /hdd_data | tail -1 | tr -dc 0-9)
[ "$U" -lt 85 ] || { echo "[a264] /hdd_data at ${U}% >= 85%, abort" | tee -a $O/run.log; exit 4; }
case ${1:?arg} in --dry|--summarize) A=$1 ;; rh|lc) A="--bench $1 --model ${2:?model}" ;; *) echo "bad arg $1"; exit 2 ;; esac
echo "[a264] $(date +%m-%d_%H:%M) start $A gpu=${CUDA_VISIBLE_DEVICES:-?}" | tee -a $O/run.log
/hdd_data/seungpil/envs/verl09/bin/python scripts/launch/a264_long_eval.py $A 2>&1 | grep --line-buffered -v -E "Processed prompts|it/s\]" | tee -a $O/run.log
rc=${PIPESTATUS[0]}
[ $rc -eq 0 ] || echo "[a264] $(date +%m-%d_%H:%M) FAILED $A rc=$rc" | tee -a $O/run.log
exit $rc
