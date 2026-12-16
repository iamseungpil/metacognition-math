#!/bin/bash
# a266 (12-12): COPY of a265_one_set_eval.sh; only change: PROMPT_VARIANT is required (plain|base_boxed, no default) and a non-plain variant
#   tags the output dir: f<K>bb_${NAME}_<set> / fbb_${NAME}_<set> for base_boxed. PROMPT_VARIANT=plain = the a265 behaviour (f_/f4_ dirs).
#   Second change: a model dir with config.json (HF dir, e.g. the sharded base model) is used as is instead of being merged (as a258_eval_one.sh).
# a265 (12-12): COPY of a232b_one_set_eval.sh; only change: EVAL_K=<n> sets the samples per problem of the contest sets (aime24 aime25 hmmt25 aime26 hmmt26)
#   and writes to $D/eval/f<n>_${NAME}_<set>/ (e.g. f4_...). EVAL_K unset or 16 = byte-for-byte the a232b behaviour (K 16, f_ dirs). hdev stays K 4.
#   The merged model is shared with a232b (same keep_hedge_m/NAME and models/merged_NAME_step<N>).
# a232b (12-01): = a232 (one test set per generate call) + accepts a raw FSDP actor dir (merged once under flock, like a117c).
# usage: a232b_one_set_eval.sh NAME MODEL_OR_ACTOR_DIR set1 [set2 ...]   sets: aime24 aime25 hmmt25 aime26 hmmt26 hdev
# NAME must end in _step<N>. Output $D/eval/f_${NAME}_<set>/ (same names as a117c/a157, so pt.py reads them).
set -uo pipefail
NAME=${1:?NAME}; M=${2:?MODEL_DIR}; shift 2
cd "${RLBT_REPO:-/home/ubuntu/seungpil/metacognition-math}"   # configs/paths.yaml: `source scripts/exp/paths.sh` sets RLBT_*; unset = the original server
case ${PROMPT_VARIANT:-} in plain) VT= ;; base_boxed) VT=bb ;; *) echo "[a266] PROMPT_VARIANT must be plain|base_boxed" >&2; exit 2 ;; esac
export PROMPT_VARIANT HF_HOME=${RLBT_HF_HOME:-/hdd_data/seungpil/scratch/hf_home} HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE:-1} VLLM_USE_DEEP_GEMM=0 MC_EAGER=0 TMPDIR=${RLBT_TMP:-/hdd_data/seungpil/tmp}
PY=${RLBT_ENV_VERL:-/hdd_data/seungpil/envs/verl09}/bin/python; D=${RLBT_WORK:-/hdd_data/seungpil/scratch}; R=${RLBT_EVAL:-$D/eval}; A=${RLBT_RUNCOPY:-$D/analysis/u_checks_0925}
S="--temperature 0.7 --top_p 0.8 --top_k 20 --max_tokens 38912 --seed 11"
# 12-16 thinking: MC_THINK=1 -> the sampling values Qwen3 gives for thinking (T .6, top-p .95), output dirs tagged t (f4bbt_...), grading after </think>.
TT=; if [ "${MC_THINK:-0}" = 1 ]; then export MC_THINK; TT=t; S="--temperature 0.6 --top_p 0.95 --top_k 20 --max_tokens ${EVAL_MAX_TOKENS:-38912} --seed 11"; fi
if [ ! -s $M/model.safetensors ] && [ ! -s $M/config.json ]; then   # a266: an HF dir (config.json, e.g. the sharded base model) is used as is (= a258)
  ST=${NAME##*_step}; G=$D/checkpoints/keep_hedge_m/$NAME/global_step_$ST; mkdir -p $G; ln -sfn $M $G/actor
  M=$(flock $D/checkpoints/keep_hedge_m/$NAME.lock $PY -m mc.probe --merge_only $G/actor | tail -1)
fi
[ -s $M/model.safetensors ] || ls $M/*safetensors* >/dev/null 2>&1 || { echo "[a232b] no model: $M" >&2; exit 3; }
rc=0; EK=${EVAL_K:-16}; case $EK in ''|*[!0-9]*) echo "[a265] EVAL_K must be a number" >&2; exit 2 ;; esac
OP=f; [ "$EK" = 16 ] || OP=f$EK; OP=$OP$VT$TT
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
  $PY $A/a79_gen_multi.py --protocol single --model_path $M --k $K $S --bench $O=$B \
    && echo "[a232b] $(date +%m-%d_%H:%M) done $s" || { echo "[a232b] $(date +%m-%d_%H:%M) FAILED $s"; rc=1; }
done
exit $rc
