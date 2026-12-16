#!/usr/bin/env bash
# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a79_rlrt_eval.sh (2026-11-09); only path lines differ (tests/check_copies.py).
. "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../env.sh"   # [paper_rlbt] all paths (RLBT_*)
# 수정 70 RLRT 평가 규약(Kim 외 2026 부록 G): avg@16·pass@16 · 온도 .7 · top-p .8 · top-k 20 · 최대 38,912 말.
# 시험 = AIME24·AIME25·HMMT25·MATH500(로컬) + 어려운 개발셋 hdev(k8) + 있으면 data/eval_extra_*.parquet(내려받은 AIME26·HMMT26·AMC23·OOD).
# 10-14: 생성만 GPU 에서 하고 채점·요약은 a79_gen.py 가 CPU 백그라운드로(summary.json 은 몇 분 늦게 생김; 내용은 mc.eval 과 같음).
# 사용: bash a79_rlrt_eval.sh 이름=모델경로 …  → eval/rl_<이름>_<시험>
set -euo pipefail
cd "$RLBT_REPO"
export PROMPT_VARIANT=plain HF_HOME=$RLBT_SCRATCH/hf_home HF_DATASETS_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 MC_EAGER=0
PY=$RLBT_ENV_VERL09/bin/python; D=$RLBT_SCRATCH
S="--temperature 0.7 --top_p 0.8 --top_k 20 --max_tokens 38912 --seed 11"
for nm in "$@"; do
  n=${nm%%=*}; m=${nm#*=}
  for b in aime24:hf:HuggingFaceH4/aime_2024:train:16 aime25:hf:math-ai/aime25:test:16 hmmt25:hf:MathArena/hmmt_feb_2025:train:16 \
           math500:hf:HuggingFaceH4/MATH-500:test:16 hdev:parquet:$D/data/hdev_all.parquet:8 \
           $(for f in $D/data/eval_extra_*.parquet; do [ -e "$f" ] && t=${f##*/eval_extra_} && echo "${t%.parquet}:parquet:$f:16"; done); do
    tag=${b%%:*}; rest=${b#*:}; k=${rest##*:}; ds=${rest%:*}; o=$D/eval/rl_${n}_${tag}
    [ -s $o/summary.json ] || [ -s $o/texts.jsonl ] || $PY $RLBT_SETUP_EVAL/a79_gen.py --protocol single --model_path $m --dataset $ds --k $k $S --out_dir $o
  done
done
echo "[a79] $* done"
