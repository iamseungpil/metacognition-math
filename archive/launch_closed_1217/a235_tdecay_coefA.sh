#!/bin/bash
# a235 (12-03): a203 복사본. 유일한 차이 = 단계 A 교사 계수 COEF_A(기본 1 = 설정 안 함 = a203/a78r 과 같은 명령·계보). COEF_A≠1 → 단계 A 에 PFX_OPSD_COEF=$COEF_A (run.sh 계보 K32l<COEF_A>, 체크포인트 충돌 없음).
#   예(P3, 교사 x3): COEF_A=3 COEF_B=0.75 RL_PFX=20480 ... (단계 B 는 이미 COEF_B 로 계보 l<COEF_B>).
# a203 (11-10): a202 복사본 = a78w + TR_DATA(기본 = a78w 와 같은 1,190행) + 완료 단계 재사용 가드(계보 이름에 데이터·무게 키가 없으므로,
# TRAIN_DONE 로 건너뛸 때 RUN_ENV.txt 의 DATA_TRAIN·PFX_WEIGHT_KEY 가 지금 값과 같아야 한다 — Fable 코드 검토 11-10).
# a78w (11-07, 실험 ④): a78v 복사본. 유일한 차이 = PFX_TRUNC 를 TRUNC 로 바꿀 수 있음(기본 zero = a78v 와 같은 명령·계보). TRUNC=mask → 잘린 이어쓰기를 결과 손실에서 제외(run.sh 계보 _tm). 선생님 KL 은 PFX_OPSD_NOCUT 없으면 잘린 행에도 남는다.
# a78v (11-06, 절제 묶음): a78u 복사본. 차이 = 고정값이던 손잡이를 env 로 바꿀 수 있음 — BW(PFX_BREAK_W, 기본 2) · REPC(PFX_REP, 기본 .25) · LRV(LR, 기본 1e-6) · ROLLN(묶음 크기, 기본 8).
#   lineage()·train() 모두 같은 값을 넘긴다(계보 = 체크포인트 폴더; run.sh 가 ROLLOUT_N≠8 → _n<k>, LR≠1e-6 → _lr<x>, PFX_OPSD_DIR=rev → _dirrev, PFX_OPSD_NOCUT=1 → _nc 를 계보에 박는다).
#   기본값이면 a78u 와 같은 명령이 된다(같은 계보). 새 절제 손잡이 PFX_OPSD_DIR / PFX_OPSD_NOCUT 는 VX 로 준다.
# a78u (11-02, 수정 106): a78r 복사본. 유일한 차이 = WKEY 로 표집 무게 열을 바꿀 수 있음(WKEY=uniform_none → 무게 없음 → verl 기본 균등 섞기).
# a78r (11-01): a78p 사본 — 단계 B 교사 계수를 COEF_B(기본 .25)로. COEF_B=1 = 교사 힘 줄이지 않는 판(decay 없음).
# a78p (10-29): 우리 방법(Tdecay 계열) 100스텝 연장 — 기존 20스텝 계보의 global_step_20 에서 이어 LSTEPS(기본 100)까지, 레시피 불변(선생님 가중 1→스텝 10 뒤 0.25 그대로). 중단 규칙: step 20 뒤 cut>128(50%) 3스텝 연속이면 STOP 기록·학습 종료·rc 75.
# 사용: JOBNAME=... VNAME=TdecayB VTAG=b TCTX=blind SEED=3 [LSTEPS=100] [BN=...] bash a78p_tdecay_long.sh   (JOBNAME = 큐 작업 이름, 로그 /hdd_data/seungpil/scratch/logs/queue_${JOBNAME}.log 를 감시; 재제출 땐 새 JOBNAME)
# 단계 A 는 산출물이 있으면 자동 건너뜀(TRAIN_DONE steps=10 → train() 즉시 반환) · 단계 B 계보 이름은 스텝 수와 무관해 lineage 는 20 으로 계산 · 보관 20/40/60/100 중 ≤LSTEPS · (아래는 a78o 원문)
# a78o (10-28): a78m + BN(눈 가린 선생님 쪽지, PFX_BLIND_NOTE; {G} = 행의 gold). a78m: a78i «Tdecay» 정확 레시피의 변형 — 선생님만 바꿈. env: VNAME(보관 이름) VTAG(계보 꼬리, 예 b) TCTX(route|blind, 기본 route) VX(추가 env, 두 단계 공통). 예: VNAME=TdecayB VTAG=b TCTX=blind SEED=3 bash a78m_tdecay_var.sh (라우팅 없음)
#   레시피는 시드 3 과 같음: 데이터 mc_pfx_hedge_route(1,190행), MP 9000, RL_PFX 7168, 잘린 답 -0.5(zero), 눈 가린 선생님 = 문제만(PFX_BLIND_NOTE 없음), PFX_TEACHER_CTX=route.
#   단계 A: TAG dapoHx(기존 dapoH 계보와 충돌 없음), STEPS=10 → keep_hedge/TdecayX_s<SEED>_step10. 단계 B: TAG dapoHxd, A 의 global_step_10 전체(옵티마이저·data.pt) 하드링크 + FIRST_REF_PFX.json + latest=10, STEPS=20, SAVE_FREQ 10 → keep_hedge/TdecayX_s<SEED>_step20.
#   전체 평가 없음(감시자 a78i_watch.sh 가 a117_full_eval.sh 를 제출). 중단 시 같은 명령으로 다시 제출하면 A·B 모두 이어감. 최신 체크포인트 하나만 남김.
# 사용: SEED=5 bash a78i_tdecay_exact.sh   ·   SMOKE=1 → 단계 A 2스텝·저장 없음
set -euo pipefail
case " ${VX:-} " in *" LR="*|*" ROLLOUT_N="*|*" PFX_BREAK_W="*|*" PFX_REP="*) echo "[a78v] VX 의 LR/ROLLOUT_N/PFX_BREAK_W/PFX_REP 는 뒤의 고정값에 덮인다 — LRV/ROLLN/BW/REPC 로 줄 것" >&2; exit 2 ;; esac
cd /home/ubuntu/seungpil/metacognition-math
export PROMPT_VARIANT=${PROMPT_VARIANT:-plain} HF_HOME=/hdd_data/seungpil/scratch/hf_home VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0
D=/hdd_data/seungpil/scratch; KP=$D/checkpoints/keep_hedge; mkdir -p "$KP"
SD=${SEED:-3}; RL=${RL_PFX:-7168}; MP=9000; TB=${TB_OVERRIDE:-32}; SMK=$([ "${SMOKE:-}" = 1 ] && echo _smk || true)
TR=${TR_DATA:-$D/data/mc_pfx_hedge_route.parquet}
[ -s $TR ] || { echo "[a78i] 데이터 없음: $TR" >&2; exit 3; }
BASEX="PFX_DISTILL=0.5 PFX_OPSD_K=32 PFX_TEACHER_CTX=${TCTX:-route} KL_COEF=0 PFX_TRUNC_R=-0.5 PFX_GUARD_ABS=0.12 ${VX:-}"
U="-u PFX_OPSD_DIR -u PFX_OPSD_NOCUT -u ROLLOUT_N -u LR -u PFX_FORK -u PFX_DISTILL -u PFX_DISTILL_SHUF -u PFX_OPSD_K -u PFX_OPSD_COEF -u PFX_TEACHER_CTX -u PFX_TEACH_POOL -u PFX_TEACH_BRIDGE -u PFX_DISTILL_CLEAN -u PFX_DISTILL_START -u PFX_DISTILL_NOTE -u PFX_KEEP -u PFX_ADV_CAP -u PFX_ONPOL -u PFX_TEACHER -u PFX_TRUNC_R -u PFX_BLIND_NOTE -u KL_COEF -u PFX_GUARD_ABS -u CKPT_DIR"

lineage() {   # $1=TAG $2=STEPS $3=추가 env → 계보 이름
  local out
  out=$(env $U $BASEX $3 ${BN:+"PFX_BLIND_NOTE=$BN"} PFX_TRUNC=${TRUNC:-zero} PFX_BREAK_W=${BW:-2} PFX_REP=${REPC:-0.25} LR=${LRV:-1e-6} ROLLOUT_N=${ROLLN:-8} LR_SCHED=constant LABEL=gold \
    CLIP_HIGH=0.28 MINI_BATCH=16 TRAIN_BATCH=$TB RESP_LEN=$RL MAX_PROMPT=$MP TAG=$1 CKPT_DIR=$(mktemp -d) bash mc/run.sh SPONT_PFX $SD $2 --dry-run | grep -oE "LINEAGE=[^ ]+" | head -1 || true)
  [ -n "${out#LINEAGE=}" ] || { echo "[a78i] 계보 계산 실패" >&2; exit 2; }
  echo "${out#LINEAGE=}"
}
train() {     # $1=TAG $2=STEPS $3=추가 env $4=계보 폴더(CK)
  if [ -e $4/TRAIN_DONE ] && grep -q "steps=$2 " $4/TRAIN_DONE; then
    grep -qF "DATA_TRAIN=$TR PFX_WEIGHT_KEY=${WKEY:-sample_weight} " $4/RUN_ENV.txt 2>/dev/null || { echo "[a203] FATAL: $4 = 다른 데이터/무게로 학습됨 (RUN_ENV.txt 불일치)" >&2; cat $4/RUN_ENV.txt >&2 2>/dev/null; exit 3; }
    echo "[a78i] $4 이미 steps=$2 완료"; return 0
  fi
  env $U $BASEX $3 ${BN:+"PFX_BLIND_NOTE=$BN"} VLLM_UTIL=0.4 PFX_TRUNC=${TRUNC:-zero} PFX_BREAK_W=${BW:-2} PFX_REP=${REPC:-0.25} ROLLOUT_N=${ROLLN:-8} LR_SCHED=constant REF_OFFLOAD=1 ACTOR_OFFLOAD=1 LABEL=gold PFX_WEIGHT_KEY=${WKEY:-sample_weight} LR=${LRV:-1e-6} \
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
CA=; [ "${COEF_A:-1}" = 1 ] || CA="PFX_OPSD_COEF=${COEF_A}"   # a235: 단계 A 교사 계수
LA=$(lineage dapoH${VTAG:?VTAG}_r${RL}b${TB}$SMK $STA "$CA"); CKA=$D/checkpoints/$LA; mkdir -p "$CKA"
cleaner "$CKA"; CLA=$!; keeper "$CKA" 10; KPA=$!
trap 'kill $CLA $KPA ${CLB:-} ${KPB:-} ${WTC:-} 2>/dev/null || true' EXIT
echo "[a78i] 단계 A 계보 $LA"
train dapoH${VTAG:?VTAG}_r${RL}b${TB}$SMK $STA "$CA" "$CKA"
[ -z "$SMK" ] || { echo "[a78i] smoke 단계 A 2스텝 끝 — $LA"; exit 0; }
wait $KPA 2>/dev/null || true; kill $CLA 2>/dev/null || true
[ -e $CKA/TRAIN_DONE ] || [ -d $CKA/global_step_10 ] || { echo "[a78i] 단계 A 산출물 없음 — 단계 B 건너뜀" >&2; exit 4; }

# ── 단계 B ──
LB=$(lineage dapoH${VTAG}d_r${RL}b${TB} 20 "PFX_OPSD_COEF=${COEF_B:-0.25}"); CKB=$D/checkpoints/$LB; mkdir -p "$CKB"
if [ ! -e "$CKB/TRAIN_DONE" ] && ! ls -d "$CKB"/global_step_* >/dev/null 2>&1; then   # 새 계보 = A 의 step 10 전체(액터+옵티마이저+data.pt) 하드링크, 같은 데이터라 표집기 상태도 잇는다
  S=$CKA/global_step_10
  [ -s "$S/actor/model_world_size_1_rank_0.pt" ] && [ -s "$S/data.pt" ] || { echo "[a78i] 시작 체크포인트 없음: $S" >&2; exit 3; }
  cp -al "$S" "$CKB/global_step_10" && echo 10 > "$CKB/latest_checkpointed_iteration.txt"
  cp -n "$CKA/FIRST_REF_PFX.json" "$CKB/" 2>/dev/null || true
  echo "[a78i] $LA/global_step_10 → $LB (하드링크; data.pt 포함)"
fi
LS=${LSTEPS:-100}; KS=; for s in 20 40 60 80 100; do if [ "$s" -le "$LS" ]; then KS="$KS $s"; fi; done
cleaner "$CKB"; CLB=$!; keeper "$CKB" $KS; KPB=$!
STOPF=$CKB/A78P_STOP; rm -f "$STOPF"; LOGF=${LOG:-$D/logs/queue_${JOBNAME:?JOBNAME}.log}   # 중단 규칙(사전등록): step>20 에서 cut>CUT_MAX(기본 = TB·ROLLN 의 75%, 폭주만 잡음) 이 3스텝 연속
kt() { local c; for c in $(pgrep -P "$1"); do kt "$c"; done; kill -TERM "$1" 2>/dev/null || true; }   # 이 스크립트의 자손 트리만 종료
( c=0; last=20; while sleep 120; do
    while read -r n k; do [ "$n" -gt "$last" ] || continue; last=$n; if [ "$k" -gt "${CUT_MAX:-$((TB*${ROLLN:-8}*3/4))}" ]; then c=$((c+1)); else c=0; fi
      [ $c -ge 3 ] || continue
      echo "[a78p] STOP cut>50% x3 at step $n" | tee -a "$LOGF"; touch "$STOPF"
      for p in $(pgrep -P $$); do [ "$p" = "$BASHPID" ] || kt "$p"; done; exit 0
    done < <(sed 's/\x1b\[[0-9;]*m//g' "$LOGF" 2>/dev/null | sed -nE 's/.*\[MC\]\[PFX\] step=([0-9]+) .*cut=([0-9]+).*/\1 \2/p')
  done ) & WTC=$!
echo "[a78i] 단계 B 계보 $LB"
RC=0; train dapoH${VTAG}d_r${RL}b${TB} $LS "PFX_OPSD_COEF=${COEF_B:-0.25}" "$CKB" || RC=$?
if [ -e "$STOPF" ]; then kill $KPB 2>/dev/null; exit 75; fi; [ $RC = 0 ] || exit $RC
for i in $(seq 40); do kill -0 $KPB 2>/dev/null || break; sleep 15; done; kill $KPB $WTC 2>/dev/null || true; echo "[a78i] TdecayX s$SD → $LA + $LB done (keep: $KP)"
