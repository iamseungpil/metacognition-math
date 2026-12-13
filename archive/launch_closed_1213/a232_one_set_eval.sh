#!/bin/bash
# a232 (12-01): same eval as a117c (f_) + a157 (sel_) but ONE test set per generate call, so a set that finished survives a kill.
# usage: a232_one_set_eval.sh NAME MODEL_DIR set1 [set2 ...]   sets: aime24 aime25 hmmt25 aime26 hmmt26 hdev
# MODEL_DIR = merged HF folder (config.json + model.safetensors). Output $D/eval/f_${NAME}_<set>/texts.jsonl (same names as a117c/a157).
set -uo pipefail
NAME=${1:?NAME}; M=${2:?MODEL_DIR}; shift 2
cd /home/ubuntu/seungpil/metacognition-math
export PROMPT_VARIANT=${PROMPT_VARIANT:-plain} HF_HOME=/hdd_data/seungpil/scratch/hf_home HF_DATASETS_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 MC_EAGER=0 TMPDIR=/hdd_data/seungpil/tmp
PY=/hdd_data/seungpil/envs/verl09/bin/python; D=/hdd_data/seungpil/scratch; R=$D/eval
S="--temperature 0.7 --top_p 0.8 --top_k 20 --max_tokens 38912 --seed 11"
[ -s $M/model.safetensors ] || { echo "[a232] no model: $M" >&2; exit 3; }
for s in "$@"; do
  case $s in
    aime24) B=hf:HuggingFaceH4/aime_2024:train; K=16 ;;
    aime25) B=hf:math-ai/aime25:test; K=16 ;;
    hmmt25) B=hf:MathArena/hmmt_feb_2025:train; K=16 ;;
    aime26) B=hf:MathArena/aime_2026:train; K=16 ;;
    hmmt26) B=hf:MathArena/hmmt_feb_2026:train; K=16 ;;
    hdev)   B=parquet:$D/data/hdev_all.parquet; K=4 ;;
    *) echo "[a232] unknown set $s" >&2; continue ;;
  esac
  O=$R/f_${NAME}_$s
  if [ -s $O/texts.jsonl ]; then echo "[a232] $s already done"; continue; fi
  echo "[a232] $(date +%m-%d_%H:%M) start $s"
  $PY $D/analysis/u_checks_0925/a79_gen_multi.py --protocol single --model_path $M --k $K $S --bench $O=$B \
    && echo "[a232] $(date +%m-%d_%H:%M) done $s" || echo "[a232] $(date +%m-%d_%H:%M) FAILED $s"
done
echo "[a232] $NAME all listed sets finished"
