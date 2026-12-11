#!/bin/bash
# a176 (11-06): THINKING-mode base-model evals (MC_THINK=1), same sampling as every other eval (T .7, top-p .8, top-k 20, 38,912 tokens, seed 11):
#   k16: AIME24 · AIME25 · HMMT25 · AIME26 · HMMT26 ; k4: hdev · MATH-500 · MATH L5 · MMLU-Pro. Outputs eval/f_<NAME>_<bench> (NAME = q17k_base | q8k_base).
# usage: bash a176_base_eval.sh NAME MODEL_DIR
set -euo pipefail
NAME=${1:?NAME}; M=${2:?MODEL}
cd /home/ubuntu/seungpil/metacognition-math
export MC_THINK=1 PROMPT_VARIANT=plain HF_HOME=/hdd_data/seungpil/scratch/hf_home HF_DATASETS_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 MC_EAGER=0 TMPDIR=/hdd_data/seungpil/tmp
PY=/hdd_data/seungpil/envs/verl09/bin/python; D=/hdd_data/seungpil/scratch; R=$D/eval; G=$D/analysis/u_checks_0925/a79_gen_multi.py
S="--temperature 0.7 --top_p 0.8 --top_k 20 --max_tokens 38912 --seed 11"
$PY $G --protocol single --model_path $M --k 16 $S --bench $R/f_${NAME}_aime24=hf:HuggingFaceH4/aime_2024:train --bench $R/f_${NAME}_aime25=hf:math-ai/aime25:test \
  --bench $R/f_${NAME}_hmmt25=hf:MathArena/hmmt_feb_2025:train --bench $R/f_${NAME}_aime26=hf:MathArena/aime_2026:train --bench $R/f_${NAME}_hmmt26=hf:MathArena/hmmt_feb_2026:train
$PY $G --protocol single --model_path $M --k 4 $S --bench $R/f_${NAME}_hdev=parquet:$D/data/hdev_all.parquet --bench $R/f_${NAME}_math500=hf:HuggingFaceH4/MATH-500:test \
  --bench $R/f_${NAME}_mathl5=parquet:$D/data/eval_extra_mathl5.parquet --bench $R/f_${NAME}_mmlupro=parquet:$D/data/eval_extra_mmlupro.parquet
echo "[a176] base eval $NAME done"
