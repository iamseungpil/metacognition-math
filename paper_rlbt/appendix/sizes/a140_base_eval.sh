#!/usr/bin/env bash
# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a140_base_eval.sh (2026-11-09); only path lines differ (tests/check_copies.py).
. "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../env.sh"   # [paper_rlbt] all paths (RLBT_*)
# a140 (10-30): Qwen3-1.7B 기본 모델 평가 — a117(AIME24·25·HMMT25 k16)·a120(MATH-500·MATH L5·MMLU-Pro·hdev k4)과 같은 생성 설정, PROMPT_VARIANT=plain, 병합 없음. 출력 eval/f_q17_base_<벤치>
set -euo pipefail
cd "$RLBT_REPO"
export PROMPT_VARIANT=plain HF_HOME=$RLBT_SCRATCH/hf_home HF_DATASETS_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 MC_EAGER=0 TMPDIR=$RLBT_TMP
PY=$RLBT_ENV_VERL09/bin/python; D=$RLBT_SCRATCH; M=${Q17:-$D/models/Qwen3-1.7B}; G=$RLBT_SETUP_EVAL/a79_gen.py
S="--temperature 0.7 --top_p 0.8 --top_k 20 --max_tokens 38912 --seed 11"
for t in aime24:HuggingFaceH4/aime_2024:train aime25:math-ai/aime25:test hmmt25:MathArena/hmmt_feb_2025:train; do
  o=$D/eval/f_q17_base_${t%%:*}; r=${t#*:}; [ -s $o/texts.jsonl ] || $PY $G --protocol single --model_path $M --dataset hf:${r} --k 16 $S --out_dir $o
done
for b in math500:hf:HuggingFaceH4/MATH-500:test mathl5:parquet:$D/data/eval_extra_mathl5.parquet mmlupro:parquet:$D/data/eval_extra_mmlupro.parquet hdev:parquet:$D/data/hdev_all.parquet; do
  tag=${b%%:*}; ds=${b#*:}; o=$D/eval/f_q17_base_${tag}; [ -s $o/texts.jsonl ] || $PY $G --protocol single --model_path $M --dataset $ds --k 4 $S --out_dir $o
done
echo "[a140] q17 base eval done"
