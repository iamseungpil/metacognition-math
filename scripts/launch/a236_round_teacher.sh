#!/bin/bash
# a236 (12-03): = a225_round_coef.sh + TEACHER_MODEL -> MC_TEACHER_PATH (frozen blind teacher/ref loads these weights; actor still starts from R2_MODEL).
#   TEACHER_MODEL unset = a225 exactly (same lineage). `bash a236_round_teacher.sh --dry-run` prints LINEAGE=... and exits.
# a225 (11-22): = a224_round.sh + COEF (PFX_OPSD_COEF, default 1) so a round can continue the main lambda schedule (COEF=.333 DEC=10 = main steps 21-31).
# a224 header follows:
#   MODEL_PATH = main run (TdecayL30k100W20 s3) step-20 weights (merged HF of keep_hedge/..._step20/actor) -> actor init AND frozen ref/teacher
#   (verl ref = actor_rollout_ref.model.path) = the step-20 self; optimizer state fresh (keep_hedge holds weights only); step counter and
#   DEC teacher schedule restart at 1. MP=17408 (prompt+prefix <= 17000 in the data); TR_DATA default = data/mc_pfx_round2_s3.parquet (a224_data.py).
#   keep 10/20 (LSTEPS default 20).
# usage: VNAME=TroundR2L30k100W20 VTAG=rd2k100dc30w20 TCTX=blind SEED=3 RL_PFX=20480 DEC=30 VX="..." bash a224_round.sh   ·   SMOKE=1 -> 2 steps, no save
set -euo pipefail
case " ${VX:-} " in *" LR="*|*" ROLLOUT_N="*|*" PFX_BREAK_W="*|*" PFX_REP="*|*" PFX_OPSD_DECAY="*|*" PFX_OPSD_COEF="*) echo "[a236] VX 에 LR/ROLLOUT_N/PFX_BREAK_W/PFX_REP/PFX_OPSD_DECAY/PFX_OPSD_COEF 금지 — LRV/ROLLN/BW/REPC/DEC 로" >&2; exit 2 ;; esac
cd /home/ubuntu/seungpil/metacognition-math
export PROMPT_VARIANT=${PROMPT_VARIANT:-plain} HF_HOME=/hdd_data/seungpil/scratch/hf_home VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0
D=/hdd_data/seungpil/scratch; KP=$D/checkpoints/keep_hedge; mkdir -p "$KP"
SD=${SEED:-3}; RL=${RL_PFX:-7168}; MP=${MP_OVR:-17408}; TB=${TB_OVERRIDE:-32}; SMK=$([ "${SMOKE:-}" = 1 ] && echo _smk || true)
TR=${TR_DATA:-$D/data/mc_pfx_round2_s3.parquet}
unset MC_TEACHER_PATH; if [ -n "${TEACHER_MODEL:-}" ]; then [ -s "$TEACHER_MODEL/config.json" ] || { echo "[a236] teacher missing: $TEACHER_MODEL" >&2; exit 3; }; export MC_TEACHER_PATH=$TEACHER_MODEL; fi
export MODEL_PATH=${R2_MODEL:-$D/models/merged_TdecayL30k100W20_s3_step20_step20}
[ -s $MODEL_PATH/model.safetensors ] || { echo "[a236] model missing: $MODEL_PATH" >&2; exit 3; }
[ -s $TR ] || { echo "[a236] 데이터 없음: $TR" >&2; exit 3; }
BASEX="PFX_DISTILL=0.5 PFX_OPSD_COEF=${COEF:-1} PFX_OPSD_K=32 PFX_TEACHER_CTX=${TCTX:-route} KL_COEF=0 PFX_TRUNC_R=-0.5 PFX_GUARD_ABS=0.12 ${VX:-} PFX_OPSD_DECAY=${DEC:-30}"
U="-u PFX_OPSD_DIR -u PFX_OPSD_NOCUT -u ROLLOUT_N -u LR -u PFX_FORK -u PFX_DISTILL -u PFX_DISTILL_SHUF -u PFX_OPSD_K -u PFX_OPSD_COEF -u PFX_OPSD_DECAY -u PFX_TEACHER_CTX -u PFX_TEACH_POOL -u PFX_TEACH_BRIDGE -u PFX_DISTILL_CLEAN -u PFX_DISTILL_START -u PFX_DISTILL_NOTE -u PFX_KEEP -u PFX_ADV_CAP -u PFX_ONPOL -u PFX_TEACHER -u PFX_TRUNC_R -u PFX_BLIND_NOTE -u KL_COEF -u PFX_GUARD_ABS -u CKPT_DIR"

lineage() {   # $1=TAG $2=STEPS → 계보 이름
  local out
  out=$(env $U $BASEX ${BN:+"PFX_BLIND_NOTE=$BN"} PFX_TRUNC=${TRUNC:-zero} PFX_BREAK_W=${BW:-2} PFX_REP=${REPC:-0.25} LR=${LRV:-1e-6} ROLLOUT_N=${ROLLN:-8} LR_SCHED=constant LABEL=gold \
    CLIP_HIGH=0.28 MINI_BATCH=16 TRAIN_BATCH=$TB RESP_LEN=$RL MAX_PROMPT=$MP TAG=$1 CKPT_DIR=$(mktemp -d) bash mc/run.sh SPONT_PFX $SD $2 --dry-run | grep -oE "LINEAGE=[^ ]+" | head -1 || true)
  [ -n "${out#LINEAGE=}" ] || { echo "[a236] 계보 계산 실패" >&2; exit 2; }
  echo "${out#LINEAGE=}"
}
train() {     # $1=TAG $2=STEPS $3=계보 폴더(CK)
  if [ -e $3/TRAIN_DONE ] && grep -q "steps=$2 " $3/TRAIN_DONE; then echo "[a236] $3 이미 steps=$2 완료"; return 0; fi
  env $U $BASEX ${BN:+"PFX_BLIND_NOTE=$BN"} VLLM_UTIL=0.4 PFX_TRUNC=${TRUNC:-zero} PFX_BREAK_W=${BW:-2} PFX_REP=${REPC:-0.25} ROLLOUT_N=${ROLLN:-8} LR_SCHED=constant REF_OFFLOAD=1 ACTOR_OFFLOAD=1 LABEL=gold PFX_WEIGHT_KEY=${WKEY:-sample_weight} LR=${LRV:-1e-6} \
    CLIP_HIGH=0.28 MINI_BATCH=16 TRAIN_BATCH=$TB RESP_LEN=$RL MAX_PROMPT=$MP DATA_VAL=$D/data/math_val_plain.parquet VERL_ENV=/hdd_data/seungpil/envs/verl09 \
    EVAL_STEPS=0 SAVE_FREQ=${SAVE_FREQ:-$([ -n "$SMK" ] && echo 0 || echo 10)} TAG=$1 DATA_TRAIN=$TR bash mc/run.sh SPONT_PFX $SD $2
}
cleaner() {   # $1=CK : 최신 하나만 남김
  ( while sleep 300; do n=$(cat "$1/latest_checkpointed_iteration.txt" 2>/dev/null) || continue; for c in "$1"/global_step_*; do [ -d "$c" ] || continue; s=${c##*_}; [ "$s" -lt "$n" ] 2>/dev/null && rm -rf "$c" && echo "[a236] 옛 체크포인트 삭제 $c (최신 $n)"; done; done ) &
}
keeper() {    # $1=CK $2.. = 보관할 스텝들 (모델 조각만 하드링크, 옵티마이저 제거, .kept)
  local CK=$1; shift
  ( for s in "$@"; do [ -z "$SMK" ] || break; N=${VNAME:?VNAME}_s${SD}_step$s; [ -e $KP/$N/.kept ] && continue
      until [ "$(cat $CK/latest_checkpointed_iteration.txt 2>/dev/null)" = $s ] && [ -d $CK/global_step_$s/actor/huggingface ]; do sleep 30; done
      sleep 60; mkdir -p $KP/$N && cp -al $CK/global_step_$s/actor $KP/$N/ && rm -f $KP/$N/actor/optim_* $KP/$N/actor/extra_state_* && touch $KP/$N/.kept && echo "[a236] $(date +%H:%M) kept $N" ; done ) &
}

LS=${LSTEPS:-20}; [ -z "$SMK" ] || LS=2
TAG=dapoH${VTAG:?VTAG}_r${RL}b${TB}$SMK
L=$(lineage $TAG $LS); [ "${1:-}" != --dry-run ] || { echo "LINEAGE=$L"; exit 0; }
CK=$D/checkpoints/$L; mkdir -p "$CK"
KS=; for s in 10 20 40 60 80 100; do if [ "$s" -le "$LS" ]; then KS="$KS $s"; fi; done
cleaner "$CK"; CL=$!; keeper "$CK" $KS; KPID=$!
trap 'kill $CL $KPID 2>/dev/null || true' EXIT
echo "[a236] 계보 $L (DEC=${DEC:-30}, steps=$LS, MODEL_PATH=$MODEL_PATH, TEACHER=${MC_TEACHER_PATH:-same},  data=$TR, MP=$MP)"
train $TAG $LS "$CK"
[ -z "$SMK" ] || { echo "[a236] smoke 2스텝 끝 — $L"; exit 0; }
for i in $(seq 40); do kill -0 $KPID 2>/dev/null || break; sleep 15; done
echo "[a236] ${VNAME} s$SD → $L done (keep: $KP)"
