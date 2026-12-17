#!/bin/bash
# Evaluate one model on test sets: generate on the GPU, grade on the CPU at the same time, wait for all grading, then exit.
# usage: PROMPT_VARIANT=plain|base_boxed [EVAL_K=4] [MC_THINK=1] eval.sh NAME MODEL_OR_ACTOR_DIR set...
#   sets: aime24 aime25 aime26 hmmt25 hmmt26 math500 amc23 hdev (always 4 samples; 12-17: hdev_clean = without the problems that are in the training data, scripts/data/clean_dev.py). NAME must end in _step<N>.
#   MODEL_OR_ACTOR_DIR: a Hugging Face model directory, or a raw FSDP actor directory (merged once, under a lock).
# Output: <eval>/f[K][bb][t]_NAME_<set>/{texts.jsonl,summary.json}; K is left out for 16 samples, bb = base_boxed prompt, t = thinking.
# Sampling: T .7, top-p .8, top-k 20, cap 38,912, seed 11 (thinking: T .6, top-p .95), the public RLRT evaluation setting.
set -uo pipefail
NAME=${1:?NAME}; M=${2:?MODEL_DIR}; shift 2
cd "${RLBT_REPO:?source scripts/exp/paths.sh}"   # configs/paths.yaml: `source scripts/exp/paths.sh` sets RLBT_*; unset = the original server
case ${PROMPT_VARIANT:-} in plain) VT= ;; base_boxed) VT=bb ;; *) echo "[eval] PROMPT_VARIANT must be plain|base_boxed" >&2; exit 2 ;; esac
export PROMPT_VARIANT HF_HOME=${RLBT_HF_HOME:?source scripts/exp/paths.sh} HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE:-1} VLLM_USE_DEEP_GEMM=0 MC_EAGER=0 TMPDIR=${RLBT_TMP:?source scripts/exp/paths.sh}
PY=${RLBT_ENV_VERL:?source scripts/exp/paths.sh}/bin/python; D=${RLBT_WORK:?source scripts/exp/paths.sh}; R=${RLBT_EVAL:?source scripts/exp/paths.sh}; HERE=$(cd "$(dirname "$0")" && pwd)
S="--temperature 0.7 --top_p 0.8 --top_k 20 --max_tokens 38912 --seed 11"
# 12-16 thinking: MC_THINK=1 -> the sampling values Qwen3 gives for thinking (T .6, top-p .95), output dirs tagged t (f4bbt_...), grading after </think>.
TT=; if [ "${MC_THINK:-0}" = 1 ]; then export MC_THINK; TT=t; S="--temperature 0.6 --top_p 0.95 --top_k 20 --max_tokens ${EVAL_MAX_TOKENS:-38912} --seed 11"; fi
if [ ! -s $M/model.safetensors ] && [ ! -s $M/config.json ]; then   # a266: an HF dir (config.json, e.g. the sharded base model) is used as is (= a258)
  ST=${NAME##*_step}; G=$D/checkpoints/keep_hedge_m/$NAME/global_step_$ST; mkdir -p $G; ln -sfn $M $G/actor
  M=$(flock $D/checkpoints/keep_hedge_m/$NAME.lock $PY -m mc.probe --merge_only $G/actor | tail -1)
fi
[ -s $M/model.safetensors ] || ls $M/*safetensors* >/dev/null 2>&1 || { echo "[eval] no model: $M" >&2; exit 3; }
rc=0; GRADERS=(); EK=${EVAL_K:-16}; case $EK in ''|*[!0-9]*) echo "[eval] EVAL_K must be a number" >&2; exit 2 ;; esac
OP=f; [ "$EK" = 16 ] || OP=f$EK; OP=$OP$VT$TT
for s in "$@"; do
  case $s in
    aime24) B=hf:HuggingFaceH4/aime_2024:train; K=$EK ;;
    aime25) B=hf:math-ai/aime25:test; K=$EK ;;
    hmmt25) B=hf:MathArena/hmmt_feb_2025:train; K=$EK ;;
    aime26) B=hf:MathArena/aime_2026:train; K=$EK ;;
    hmmt26) B=hf:MathArena/hmmt_feb_2026:train; K=$EK ;;
    math500) B=hf:HuggingFaceH4/MATH-500:test; K=$EK ;;
    amc23)  B=hf:math-ai/amc23:test; K=$EK ;;
    hdev)   B=parquet:$D/data/hdev_clean.parquet; K=4 ;;
    *) echo "[eval] unknown set $s" >&2; rc=2; continue ;;
  esac
  O=$R/${OP}_${NAME}_$s
  if [ ! -s "$O/texts.jsonl" ]; then
    echo "[eval] $(date +%m-%d_%H:%M) start $s"
    $PY $HERE/eval_generate.py --model_path $M --k $K $S --bench $O=$B || { echo "[eval] $(date +%m-%d_%H:%M) FAILED $s"; rc=1; continue; }
  fi
  if [ ! -s "$O/summary.json" ]; then CUDA_VISIBLE_DEVICES="" $PY $HERE/eval_generate.py --grade "$O" > "$O/grade.log" 2>&1 & GRADERS+=("$!:$O"); fi
done
for g in ${GRADERS[@]+"${GRADERS[@]}"}; do wait "${g%%:*}" || { echo "[eval] grading FAILED ${g#*:}"; rc=1; }; done
exit $rc
