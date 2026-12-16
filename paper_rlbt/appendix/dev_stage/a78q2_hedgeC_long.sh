#!/bin/bash
# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a78q2_hedgeC_long.sh (2026-11-09); only path lines differ (tests/check_copies.py).
. "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../env.sh"   # [paper_rlbt] all paths (RLBT_*)
# a78q (10-29): 헷지 GRPO 대조(hedgeC, 선생님 없음) 100스텝판. a78d 의 hedgeC 레시피 그대로(데이터 mc_pfx_hedge_route, MP 9000, RL_PFX 7168, 잘린 답 -0.5(zero), KL 0, 가드 .12, LR 1e-6, 문제 32/스텝, 미니배치 16, SAVE_FREQ 10).
#   원 hedgeC 계보(…dapoH_r7168b32)는 TRAIN_DONE steps=30 이고 global_step_* 가 전부 지워져(옵티마이저·data.pt 없음) 이어받기 불가 → 처음부터 LSTEPS(기본 100)스텝.
#   옛 계보(latest=30·TRAIN_DONE·rollouts 로그)와 섞이지 않게 새 꼬리표 dapoHL 사용(레시피엔 영향 없음). 보관: step 20/40/60/100 중 ≤LSTEPS → keep_hedge/hedgeC_s<SEED>_step<N>/ (옵티마이저 제거, .kept). 이미 .kept 인 것(옛 step20)은 건너뜀 — 새 실행의 step 20 은 hedgeCL_s<SEED>_step20 으로 따로 보관.
#   중단(rc 75 등)은 같은 명령으로 다시 제출하면 resume_mode=auto 로 이어짐. 중단 규칙 없음.
# 사용: SEED=3 [LSTEPS=100] bash a78q_hedgeC_long.sh   ·   DRY=1 → 계보 이름만 출력
set -euo pipefail
cd "$RLBT_REPO"
export PROMPT_VARIANT=plain HF_HOME=$RLBT_SCRATCH/hf_home VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0
D=$RLBT_SCRATCH; KP=$D/checkpoints/keep_hedge; mkdir -p "$KP"
SD=${SEED:-3}; LS=${LSTEPS:-100}; RL=7168; MP=9000; TB=32; TR=$D/data/mc_pfx_hedge_route.parquet; TG=${LTAG:-dapoHL}_r${RL}b${TB}
[ -s $TR ] || { echo "[a78q] 데이터 없음: $TR" >&2; exit 3; }
X="KL_COEF=0 PFX_TRUNC_R=-0.5 PFX_GUARD_ABS=9"
U="-u PFX_FORK -u PFX_DISTILL -u PFX_DISTILL_SHUF -u PFX_OPSD_K -u PFX_OPSD_COEF -u PFX_TEACHER_CTX -u PFX_TEACH_POOL -u PFX_TEACH_BRIDGE -u PFX_DISTILL_CLEAN -u PFX_DISTILL_START -u PFX_DISTILL_NOTE -u PFX_KEEP -u PFX_ADV_CAP -u PFX_ONPOL -u PFX_TEACHER -u PFX_TRUNC_R -u PFX_BLIND_NOTE -u KL_COEF -u PFX_GUARD_ABS -u CKPT_DIR"
OUTL=$(env $U $X PFX_TRUNC=zero PFX_BREAK_W=2 PFX_REP=0.25 LR_SCHED=constant LABEL=gold \
  CLIP_HIGH=0.28 MINI_BATCH=16 TRAIN_BATCH=$TB RESP_LEN=$RL MAX_PROMPT=$MP TAG=$TG CKPT_DIR=$(mktemp -d) bash mc/run.sh SPONT_PFX $SD $LS --dry-run | grep -oE "LINEAGE=[^ ]+" | head -1 || true)
L=${OUTL#LINEAGE=}; [ -n "$L" ] || { echo "[a78q] 계보 계산 실패" >&2; exit 2; }
[ -z "${DRY:-}" ] || { echo "$L"; exit 0; }
CK=$D/checkpoints/$L; mkdir -p "$CK"; echo "[a78q] 계보 $L"
( while sleep 300; do n=$(cat "$CK/latest_checkpointed_iteration.txt" 2>/dev/null) || continue; for c in "$CK"/global_step_*; do [ -d "$c" ] || continue; s=${c##*_}; [ "$s" -lt "$n" ] 2>/dev/null && rm -rf "$c" && echo "[a78c] 옛 체크포인트 삭제 $c (최신 $n)"; done; done ) & CLEAN=$!
( for s in 20 40 60 100; do [ "$s" -le "$LS" ] || break
    N=hedgeC_s${SD}_step$s; [ "$s" != 20 ] || N=hedgeCL_s${SD}_step20; [ -e $KP/$N/.kept ] && continue
    until [ "$(cat $CK/latest_checkpointed_iteration.txt 2>/dev/null)" = $s ] && [ -d $CK/global_step_$s/actor/huggingface ]; do sleep 30; done
    sleep 60; mkdir -p $KP/$N && cp -al $CK/global_step_$s/actor $KP/$N/ && rm -f $KP/$N/actor/optim_* $KP/$N/actor/extra_state_* && touch $KP/$N/.kept && echo "[a78q] $(date +%H:%M) kept $N" ; done ) & KEEP=$!
trap 'kill $CLEAN $KEEP 2>/dev/null || true' EXIT
[ -e $CK/TRAIN_DONE ] && grep -q "steps=$LS " $CK/TRAIN_DONE || env $U $X VLLM_UTIL=0.4 \
  PFX_TRUNC=zero PFX_BREAK_W=2 PFX_REP=0.25 LR_SCHED=constant REF_OFFLOAD=1 ACTOR_OFFLOAD=1 LABEL=gold PFX_WEIGHT_KEY=sample_weight LR=1e-6 \
  CLIP_HIGH=0.28 MINI_BATCH=16 TRAIN_BATCH=$TB RESP_LEN=$RL MAX_PROMPT=$MP DATA_VAL=$D/data/math_val_plain.parquet VERL_ENV=$RLBT_ENV_VERL09 \
  EVAL_STEPS=0 SAVE_FREQ=10 TAG=$TG DATA_TRAIN=$TR bash mc/run.sh SPONT_PFX $SD $LS
for i in $(seq 40); do kill -0 $KEEP 2>/dev/null || break; sleep 15; done; echo "[a78q] hedgeC s$SD → $L done (keep: $KP)"
