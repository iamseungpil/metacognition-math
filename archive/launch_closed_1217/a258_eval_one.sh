#!/bin/bash
# a258 (12-09): = a232b_one_set_eval.sh (scripts/exp/eval.sh) for the Qwen3-4B-Base family. Only changes:
#   * PROMPT_VARIANT=base_boxed (public RLRT Base format: user turn = problem + "\nPlease reason step by step, and put your final answer within \boxed{}.",
#     chat template left alone, no empty <think></think>),
#   * max_tokens 30720 (Qwen3-4B-Base has 32,768 positions; a232b's 38,912 + 2,048 prompt window does not fit),
#   * an HF dir with config.json (sharded Base weights) is used as is; only a raw FSDP actor dir is merged (same merge as a232b).
#   Same sets, k=16 (hdev k=4), T .7 / top-p .8 / top-k 20, seed 11, output eval/f_<NAME>_<set>/ (graded by a79_gen.py --grade, detached).
# usage (GPU queue only): bash a258_eval_one.sh NAME MODEL_OR_ACTOR_DIR set1 [set2 ...]     NAME must end in _step<N>
set -uo pipefail
NAME=${1:?NAME}; M=${2:?MODEL_DIR}; shift 2
cd /home/ubuntu/seungpil/metacognition-math
export PROMPT_VARIANT=base_boxed HF_HOME=/hdd_data/seungpil/scratch/hf_home HF_DATASETS_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 MC_EAGER=0 TMPDIR=/hdd_data/seungpil/tmp
: "${CUDA_VISIBLE_DEVICES:?run through the GPU queue}"
PY=/hdd_data/seungpil/envs/verl09/bin/python; D=/hdd_data/seungpil/scratch; R=$D/eval
S="--temperature 0.7 --top_p 0.8 --top_k 20 --max_tokens ${MAXT:-30720} --seed 11"
if [ ! -s $M/config.json ]; then
  ST=${NAME##*_step}; G=$D/checkpoints/keep_hedge_m/$NAME/global_step_$ST; mkdir -p $G; ln -sfn $M $G/actor
  M=$(flock $D/checkpoints/keep_hedge_m/$NAME.lock $PY -m mc.probe --merge_only $G/actor | tail -1)
fi
ls $M/*.safetensors >/dev/null 2>&1 || { echo "[a258 eval] no model: $M" >&2; exit 3; }
rc=0
for s in "$@"; do
  case $s in
    aime24) B=hf:HuggingFaceH4/aime_2024:train; K=16 ;;
    aime25) B=hf:math-ai/aime25:test; K=16 ;;
    hmmt25) B=hf:MathArena/hmmt_feb_2025:train; K=16 ;;
    aime26) B=hf:MathArena/aime_2026:train; K=16 ;;
    hmmt26) B=hf:MathArena/hmmt_feb_2026:train; K=16 ;;
    hdev)   B=parquet:$D/data/hdev_all.parquet; K=4 ;;
    *) echo "[a258 eval] unknown set $s" >&2; rc=2; continue ;;
  esac
  O=$R/f_${NAME}_$s
  if [ -s $O/texts.jsonl ]; then echo "[a258 eval] $s already done"; continue; fi
  echo "[a258 eval] $(date +%m-%d_%H:%M) start $s ($M)"
  $PY $D/analysis/u_checks_0925/a79_gen_multi.py --protocol single --model_path $M --k $K $S --bench $O=$B \
    && echo "[a258 eval] $(date +%m-%d_%H:%M) done $s" || { echo "[a258 eval] $(date +%m-%d_%H:%M) FAILED $s"; rc=1; }
done
exit $rc
