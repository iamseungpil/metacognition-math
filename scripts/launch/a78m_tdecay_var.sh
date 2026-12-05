#!/bin/bash
# a78m (10-28): a78i «Tdecay» 정확 레시피의 변형 — 선생님만 바꿈. env: VNAME(보관 이름) VTAG(계보 꼬리, 예 b) TCTX(route|blind, 기본 route) VX(추가 env, 두 단계 공통). 예: VNAME=TdecayB VTAG=b TCTX=blind SEED=3 bash a78m_tdecay_var.sh (라우팅 없음)
#   레시피는 시드 3 과 같음: 데이터 mc_pfx_hedge_route(1,190행), MP 9000, RL_PFX 7168, 잘린 답 -0.5(zero), 눈 가린 선생님 = 문제만(PFX_BLIND_NOTE 없음), PFX_TEACHER_CTX=route.
#   단계 A: TAG dapoHx(기존 dapoH 계보와 충돌 없음), STEPS=10 → keep_hedge/TdecayX_s<SEED>_step10. 단계 B: TAG dapoHxd, A 의 global_step_10 전체(옵티마이저·data.pt) 하드링크 + FIRST_REF_PFX.json + latest=10, STEPS=20, SAVE_FREQ 10 → keep_hedge/TdecayX_s<SEED>_step20.
#   전체 평가 없음(감시자 a78i_watch.sh 가 a117_full_eval.sh 를 제출). 중단 시 같은 명령으로 다시 제출하면 A·B 모두 이어감. 최신 체크포인트 하나만 남김.
# 사용: SEED=5 bash a78i_tdecay_exact.sh   ·   SMOKE=1 → 단계 A 2스텝·저장 없음
set -euo pipefail
cd /home/ubuntu/seungpil/metacognition-math
export PROMPT_VARIANT=plain HF_HOME=/hdd_data/seungpil/scratch/hf_home VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0
D=/hdd_data/seungpil/scratch; KP=$D/checkpoints/keep_hedge; mkdir -p "$KP"
SD=${SEED:-3}; RL=${RL_PFX:-7168}; MP=9000; TB=${TB_OVERRIDE:-32}; SMK=$([ "${SMOKE:-}" = 1 ] && echo _smk || true)
TR=$D/data/mc_pfx_hedge_route.parquet
[ -s $TR ] || { echo "[a78i] 데이터 없음: $TR" >&2; exit 3; }
BASEX="PFX_DISTILL=0.5 PFX_OPSD_K=32 PFX_TEACHER_CTX=${TCTX:-route} KL_COEF=0 PFX_TRUNC_R=-0.5 PFX_GUARD_ABS=0.12 ${VX:-}"
U="-u PFX_FORK -u PFX_DISTILL -u PFX_DISTILL_SHUF -u PFX_OPSD_K -u PFX_OPSD_COEF -u PFX_TEACHER_CTX -u PFX_TEACH_POOL -u PFX_TEACH_BRIDGE -u PFX_DISTILL_CLEAN -u PFX_DISTILL_START -u PFX_DISTILL_NOTE -u PFX_KEEP -u PFX_ADV_CAP -u PFX_ONPOL -u PFX_TEACHER -u PFX_TRUNC_R -u PFX_BLIND_NOTE -u KL_COEF -u PFX_GUARD_ABS -u CKPT_DIR"

lineage() {   # $1=TAG $2=STEPS $3=추가 env → 계보 이름
  local out
  out=$(env $U $BASEX $3 PFX_TRUNC=zero PFX_BREAK_W=2 PFX_REP=0.25 LR_SCHED=constant LABEL=gold \
    CLIP_HIGH=0.28 MINI_BATCH=16 TRAIN_BATCH=$TB RESP_LEN=$RL MAX_PROMPT=$MP TAG=$1 CKPT_DIR=$(mktemp -d) bash mc/run.sh SPONT_PFX $SD $2 --dry-run | grep -oE "LINEAGE=[^ ]+" | head -1 || true)
  [ -n "${out#LINEAGE=}" ] || { echo "[a78i] 계보 계산 실패" >&2; exit 2; }
  echo "${out#LINEAGE=}"
}
train() {     # $1=TAG $2=STEPS $3=추가 env $4=계보 폴더(CK)
  [ -e $4/TRAIN_DONE ] && grep -q "steps=$2 " $4/TRAIN_DONE && { echo "[a78i] $4 이미 steps=$2 완료"; return 0; }
  env $U $BASEX $3 VLLM_UTIL=0.4 PFX_TRUNC=zero PFX_BREAK_W=2 PFX_REP=0.25 LR_SCHED=constant REF_OFFLOAD=1 ACTOR_OFFLOAD=1 LABEL=gold PFX_WEIGHT_KEY=sample_weight LR=1e-6 \
    CLIP_HIGH=0.28 MINI_BATCH=16 TRAIN_BATCH=$TB RESP_LEN=$RL MAX_PROMPT=$MP DATA_VAL=$D/data/math_val_plain.parquet VERL_ENV=/hdd_data/seungpil/envs/verl09 \
    EVAL_STEPS=0 SAVE_FREQ=${SAVE_FREQ:-$([ -n "$SMK" ] && echo 0 || echo 10)} TAG=$1 DATA_TRAIN=$TR bash mc/run.sh SPONT_PFX $SD $2
}
cleaner() {   # $1=CK : 최신 하나만 남김
  ( while sleep 300; do n=$(cat "$1/latest_checkpointed_iteration.txt" 2>/dev/null) || continue; for c in "$1"/global_step_*; do [ -d "$c" ] || continue; s=${c##*_}; [ "$s" -lt "$n" ] 2>/dev/null && rm -rf "$c" && echo "[a78c] 옛 체크포인트 삭제 $c (최신 $n)"; done; done ) &
}
keeper() {    # $1=CK $2.. = 보관할 스텝들 (모델 조각만 하드링크, 옵티마이저 제거, .kept)
  local CK=$1; shift
  ( for s in "$@"; do [ -z "$SMK" ] || break; N=${VNAME:?VNAME}_s${SD}_step$s; [ -e $KP/$N/.kept ] && continue
      until [ "$(cat $CK/latest_checkpointed_iteration.txt 2>/dev/null)" = $s ] && [ -d $CK/global_step_$s/actor/huggingface ]; do sleep 30; done
      sleep 60; mkdir -p $KP/$N && cp -al $CK/global_step_$s/actor $KP/$N/ && rm -f $KP/$N/actor/optim_* $KP/$N/actor/extra_state_* && touch $KP/$N/.kept && echo "[a78i] $(date +%H:%M) kept $N" ; done ) &
}

# ── 단계 A ──
STA=10; [ -z "$SMK" ] || STA=2
LA=$(lineage dapoH${VTAG:?VTAG}_r${RL}b${TB}$SMK $STA ""); CKA=$D/checkpoints/$LA; mkdir -p "$CKA"
cleaner "$CKA"; CLA=$!; keeper "$CKA" 10; KPA=$!
trap 'kill $CLA $KPA ${CLB:-} ${KPB:-} 2>/dev/null' EXIT
echo "[a78i] 단계 A 계보 $LA"
train dapoH${VTAG:?VTAG}_r${RL}b${TB}$SMK $STA "" "$CKA"
[ -z "$SMK" ] || { echo "[a78i] smoke 단계 A 2스텝 끝 — $LA"; exit 0; }
wait $KPA 2>/dev/null || true; kill $CLA 2>/dev/null || true
[ -e $CKA/TRAIN_DONE ] || [ -d $CKA/global_step_10 ] || { echo "[a78i] 단계 A 산출물 없음 — 단계 B 건너뜀" >&2; exit 4; }

# ── 단계 B ──
LB=$(lineage dapoH${VTAG}d_r${RL}b${TB} 20 "PFX_OPSD_COEF=0.25"); CKB=$D/checkpoints/$LB; mkdir -p "$CKB"
if [ ! -e "$CKB/TRAIN_DONE" ] && ! ls -d "$CKB"/global_step_* >/dev/null 2>&1; then   # 새 계보 = A 의 step 10 전체(액터+옵티마이저+data.pt) 하드링크, 같은 데이터라 표집기 상태도 잇는다
  S=$CKA/global_step_10
  [ -s "$S/actor/model_world_size_1_rank_0.pt" ] && [ -s "$S/data.pt" ] || { echo "[a78i] 시작 체크포인트 없음: $S" >&2; exit 3; }
  cp -al "$S" "$CKB/global_step_10" && echo 10 > "$CKB/latest_checkpointed_iteration.txt"
  cp -n "$CKA/FIRST_REF_PFX.json" "$CKB/" 2>/dev/null || true
  echo "[a78i] $LA/global_step_10 → $LB (하드링크; data.pt 포함)"
fi
cleaner "$CKB"; CLB=$!; keeper "$CKB" 20; KPB=$!
echo "[a78i] 단계 B 계보 $LB"
train dapoH${VTAG}d_r${RL}b${TB} 20 "PFX_OPSD_COEF=0.25" "$CKB"
wait $KPB 2>/dev/null || true; echo "[a78i] TdecayX s$SD → $LA + $LB done (keep: $KP)"
