#!/bin/bash
# a265 (12-12): COPY of a232b_one_set_eval.sh; only change: EVAL_K=<n> sets the samples per problem of the contest sets (aime24 aime25 hmmt25 aime26 hmmt26)
#   and writes to $D/eval/f<n>_${NAME}_<set>/ (e.g. f4_...). EVAL_K unset or 16 = byte-for-byte the a232b behaviour (K 16, f_ dirs). hdev stays K 4.
#   The merged model is shared with a232b (same keep_hedge_m/NAME and models/merged_NAME_step<N>).
# a232b (12-01): = a232 (one test set per generate call) + accepts a raw FSDP actor dir (merged once under flock, like a117c).
# usage: a232b_one_set_eval.sh NAME MODEL_OR_ACTOR_DIR set1 [set2 ...]   sets: aime24 aime25 hmmt25 aime26 hmmt26 hdev
# NAME must end in _step<N>. Output $D/eval/f_${NAME}_<set>/ (same names as a117c/a157, so pt.py reads them).
set -uo pipefail
NAME=${1:?NAME}; M=${2:?MODEL_DIR}; shift 2
cd /home/ubuntu/seungpil/metacognition-math
export PROMPT_VARIANT=${PROMPT_VARIANT:-plain} HF_HOME=/hdd_data/seungpil/scratch/hf_home HF_DATASETS_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 MC_EAGER=0 TMPDIR=/hdd_data/seungpil/tmp
PY=/hdd_data/seungpil/envs/verl09/bin/python; D=/hdd_data/seungpil/scratch; R=$D/eval
S="--temperature 0.7 --top_p 0.8 --top_k 20 --max_tokens 38912 --seed 11"
if [ ! -s $M/model.safetensors ]; then
  ST=${NAME##*_step}; G=$D/checkpoints/keep_hedge_m/$NAME/global_step_$ST; mkdir -p $G; ln -sfn $M $G/actor
  M=$(flock $D/checkpoints/keep_hedge_m/$NAME.lock $PY -m mc.probe --merge_only $G/actor | tail -1)
fi
[ -s $M/model.safetensors ] || ls $M/*safetensors* >/dev/null 2>&1 || { echo "[a232b] no model: $M" >&2; exit 3; }
rc=0; EK=${EVAL_K:-16}; case $EK in ''|*[!0-9]*) echo "[a265] EVAL_K must be a number" >&2; exit 2 ;; esac
OP=f; [ "$EK" = 16 ] || OP=f$EK
for s in "$@"; do
  case $s in
    aime24) B=hf:HuggingFaceH4/aime_2024:train; K=$EK ;;
    aime25) B=hf:math-ai/aime25:test; K=$EK ;;
    hmmt25) B=hf:MathArena/hmmt_feb_2025:train; K=$EK ;;
    aime26) B=hf:MathArena/aime_2026:train; K=$EK ;;
    hmmt26) B=hf:MathArena/hmmt_feb_2026:train; K=$EK ;;
    hdev)   B=parquet:$D/data/hdev_all.parquet; K=4 ;;
    *) echo "[a232b] unknown set $s" >&2; rc=2; continue ;;
  esac
  O=$R/${OP}_${NAME}_$s
  if [ -s $O/texts.jsonl ]; then echo "[a232b] $s already done"; continue; fi
  echo "[a232b] $(date +%m-%d_%H:%M) start $s"
  $PY $D/analysis/u_checks_0925/a79_gen_multi.py --protocol single --model_path $M --k $K $S --bench $O=$B \
    && echo "[a232b] $(date +%m-%d_%H:%M) done $s" || { echo "[a232b] $(date +%m-%d_%H:%M) FAILED $s"; rc=1; }
done
exit $rc
