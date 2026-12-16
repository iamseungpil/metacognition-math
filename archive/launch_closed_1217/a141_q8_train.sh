#!/bin/bash
# a141 (10-31): Qwen3-8B (비사고 모드, 빈 think 블록) 학습 — a140_q17_train.sh 의 복제(레시피 그대로), 모델·데이터·이름만 Qwen3-8B(q8_*), GPU 수 N_GPUS(기본 2; 큐 워커가 GPU 한 장만 주므로 N_GPUS=2 는 gpus:2 를 지원하는 큐에서만).
#   VLLM_UTIL 기본 0.5 (8B 가중치 16GB 뒤 KV 여유), 보관 폴더 keep_q8 (옵티마이저 제거; 평가 뒤 a141_eval_q8.sh 가 지운다).
#   MODE=B      : a78p 단계 A(10스텝, 선생님 가중 1) → 단계 B(PFX_OPSD_COEF=.25 로 LSTEPS 까지). PFX_DISTILL .5 · PFX_OPSD_K 32 · PFX_TEACHER_CTX blind · KL 0 · TRUNC zero(-0.5) · 가드 9 · 응답 7168 · MP 9000
#   MODE=pfx    : B 와 같은 데이터·값, 선생님 항만 끔(PFX_DISTILL·PFX_OPSD_K·PFX_TEACHER_CTX 없음) — 단일 단계 LSTEPS (= Qwen hedgeC)
#   MODE=grpo   : 앞부분 없는 GRPO(데이터 q8_grpo_train.parquet) · 응답 12288 · MP 2048 · TRUNC zero(보상 0) · KL 0 — 단일 단계
#   공통: PROMPT_VARIANT=plain · lr 1e-6 constant · 문제 32 × 8 · 미니배치 16 · clip .2/.28 · SAVE_FREQ 10 · 보관 20/40/60/100(모델 조각만 하드링크 → checkpoints/keep_q8/q8_<B|grpopfx|grpo>_s<SEED>_step<N>)
# 사용: JOBNAME=q8_B_s3 MODE=B SEED=3 [N_GPUS=2] [LSTEPS=100] bash a141_q8_train.sh   (큐로만 제출; 중단 뒤 같은 명령 = 이어 하기)
#   SMOKE=1 [SMOKE_SAVE=1]: 2스텝(smoke 데이터 q8_smoke_pfx|nopfx.parquet, 꼬리표 _smk, SMOKE_SAVE=1 이면 step 2 저장) · 보관·STOP 감시 없음.
set -euo pipefail
cd /home/ubuntu/seungpil/metacognition-math
MODE=${MODE:?MODE=B|pfx|grpo}; SD=${SEED:-3}; LS=${LSTEPS:-100}; SMK=$([ "${SMOKE:-}" = 1 ] && echo _smk || true)
export PROMPT_VARIANT=plain HF_HOME=/hdd_data/seungpil/scratch/hf_home VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 TMPDIR=/hdd_data/seungpil/tmp
export MODEL_PATH=${Q8:-/hdd_data/seungpil/scratch/models/Qwen3-8B}; export N_GPUS=${N_GPUS:-2}
KN=$MODE; [ "$MODE" != pfx ] || KN=grpopfx
D=/hdd_data/seungpil/scratch; KP=$D/checkpoints/keep_q8; mkdir -p "$KP"; TB=32
case "$MODE" in
  B)    X="PFX_DISTILL=0.5 PFX_OPSD_K=32 PFX_TEACHER_CTX=blind KL_COEF=0 PFX_TRUNC_R=-0.5 PFX_GUARD_ABS=9"; RL=7168; MP=9000; TR=$D/data/q8_B_train.parquet;    VT=q8B; [ -z "$SMK" ] || TR=$D/data/q8_smoke_pfx.parquet ;;
  pfx)  X="KL_COEF=0 PFX_TRUNC_R=-0.5 PFX_GUARD_ABS=9";                                                              RL=7168; MP=9000; TR=$D/data/q8_B_train.parquet;    VT=q8P; [ -z "$SMK" ] || TR=$D/data/q8_smoke_pfx.parquet ;;
  grpo) X="KL_COEF=0 PFX_GUARD_ABS=9";                                                                               RL=12288; MP=2048; TR=$D/data/q8_grpo_train.parquet; VT=q8G; [ -z "$SMK" ] || TR=$D/data/q8_smoke_nopfx.parquet ;;
  *) echo "MODE=B|pfx|grpo" >&2; exit 2 ;;
esac
[ -s $TR ] || { echo "[a141] 데이터 없음: $TR" >&2; exit 3; }
U="-u PFX_FORK -u PFX_DISTILL -u PFX_DISTILL_SHUF -u PFX_OPSD_K -u PFX_OPSD_COEF -u PFX_TEACHER_CTX -u PFX_TEACH_POOL -u PFX_TEACH_BRIDGE -u PFX_DISTILL_CLEAN -u PFX_DISTILL_START -u PFX_DISTILL_NOTE -u PFX_KEEP -u PFX_ADV_CAP -u PFX_ONPOL -u PFX_TEACHER -u PFX_TRUNC_R -u PFX_BLIND_NOTE -u KL_COEF -u PFX_GUARD_ABS -u CKPT_DIR"

lineage() {   # $1=TAG $2=STEPS $3=추가 env → 계보 이름
  local out
  out=$(env $U $X $3 PFX_TRUNC=zero PFX_BREAK_W=2 PFX_REP=0.25 LR_SCHED=constant LABEL=gold \
    CLIP_HIGH=0.28 MINI_BATCH=16 TRAIN_BATCH=$TB RESP_LEN=$RL MAX_PROMPT=$MP TAG=$1 CKPT_DIR=$(mktemp -d) bash mc/run.sh SPONT_PFX $SD $2 --dry-run | grep -oE "LINEAGE=[^ ]+" | head -1 || true)
  [ -n "${out#LINEAGE=}" ] || { echo "[a141] 계보 계산 실패" >&2; exit 2; }
  echo "${out#LINEAGE=}"
}
train() {     # $1=TAG $2=STEPS $3=추가 env $4=계보 폴더(CK)
  [ -e $4/TRAIN_DONE ] && grep -q "steps=$2 " $4/TRAIN_DONE && { echo "[a141] $4 이미 steps=$2 완료"; return 0; }
  env $U $X $3 VLLM_UTIL=${VLLM_UTIL:-0.5} PFX_TRUNC=zero PFX_BREAK_W=2 PFX_REP=0.25 LR_SCHED=constant REF_OFFLOAD=1 ACTOR_OFFLOAD=1 LABEL=gold PFX_WEIGHT_KEY=sample_weight LR=1e-6 \
    CLIP_HIGH=0.28 MINI_BATCH=16 TRAIN_BATCH=$TB RESP_LEN=$RL MAX_PROMPT=$MP DATA_VAL=$D/data/math_val_plain.parquet VERL_ENV=/hdd_data/seungpil/envs/verl09 \
    EVAL_STEPS=0 SAVE_FREQ=${SAVE_FREQ:-$([ -z "$SMK" ] && echo 10 || { [ "${SMOKE_SAVE:-}" = 1 ] && echo 2 || echo 0; })} TAG=$1 DATA_TRAIN=$TR bash mc/run.sh SPONT_PFX $SD $2
}
cleaner() {   # $1=CK : 최신 하나만 남김
  ( while sleep 300; do n=$(cat "$1/latest_checkpointed_iteration.txt" 2>/dev/null) || continue; for c in "$1"/global_step_*; do [ -d "$c" ] || continue; s=${c##*_}; [ "$s" -lt "$n" ] 2>/dev/null && rm -rf "$c" && echo "[a141] 옛 체크포인트 삭제 $c (최신 $n)"; done; done ) &
}
keeper() {    # $1=CK $2.. = 보관할 스텝들 (모델 조각만 하드링크, 옵티마이저 제거, .kept)
  local CK=$1; shift
  ( for s in "$@"; do [ -z "$SMK" ] || break; N=q8_${KN}_s${SD}_step$s; [ -e $KP/$N/.kept ] && continue
      until [ "$(cat $CK/latest_checkpointed_iteration.txt 2>/dev/null)" = $s ] && [ -d $CK/global_step_$s/actor/huggingface ]; do sleep 30; done
      sleep 60; mkdir -p $KP/$N && cp -al $CK/global_step_$s/actor $KP/$N/ && rm -f $KP/$N/actor/optim_* $KP/$N/actor/extra_state_* && touch $KP/$N/.kept && echo "[a141] $(date +%H:%M) kept $N" ; done ) &
}
KS=; for s in 20 40 60 100; do if [ "$s" -le "$LS" ]; then KS="$KS $s"; fi; done

if [ "$MODE" != B ]; then   # ── 단일 단계(pfx · grpo) ──
  ST=$LS; [ -z "$SMK" ] || ST=2
  TG=${VT}_r${RL}b${TB}$SMK; L=$(lineage $TG $ST ""); CK=$D/checkpoints/$L; mkdir -p "$CK"; echo "[a141] $MODE 계보 $L"
  cleaner "$CK"; CL=$!; keeper "$CK" $KS; KP1=$!
  trap 'kill $CL $KP1 2>/dev/null || true' EXIT
  train $TG $ST "" "$CK"
  [ -z "$SMK" ] || { echo "[a141] smoke $MODE 2스텝 끝 — $L"; exit 0; }
  for i in $(seq 40); do kill -0 $KP1 2>/dev/null || break; sleep 15; done; echo "[a141] q8 $MODE s$SD → $L done (keep: $KP)"; exit 0
fi

# ── MODE=B 단계 A (a78p 와 같음) ──
STA=10; [ -z "$SMK" ] || STA=2
TGA=dapoH${VT}_r${RL}b${TB}$SMK; LA=$(lineage $TGA $STA ""); CKA=$D/checkpoints/$LA; mkdir -p "$CKA"
cleaner "$CKA"; CLA=$!; keeper "$CKA" 10; KPA=$!
trap 'kill $CLA $KPA ${CLB:-} ${KPB:-} ${WTC:-} ${FRA:-} 2>/dev/null || true' EXIT
echo "[a141] 단계 A 계보 $LA"
train $TGA $STA "" "$CKA"
[ -z "$SMK" ] || { echo "[a141] smoke 단계 A 2스텝 끝 — $LA"; exit 0; }
wait $KPA 2>/dev/null || true; kill $CLA 2>/dev/null || true
[ -e $CKA/TRAIN_DONE ] || [ -d $CKA/global_step_10 ] || { echo "[a141] 단계 A 산출물 없음 — 단계 B 건너뜀" >&2; exit 4; }

# ── 단계 B ──
TGB=dapoH${VT}d_r${RL}b${TB}; LB=$(lineage $TGB 20 "PFX_OPSD_COEF=0.25"); CKB=$D/checkpoints/$LB; mkdir -p "$CKB"
if [ ! -e "$CKB/TRAIN_DONE" ] && ! ls -d "$CKB"/global_step_* >/dev/null 2>&1; then   # 새 계보 = A 의 step 10 전체(액터+옵티마이저+data.pt) 하드링크
  S=$CKA/global_step_10
  [ -s "$S/actor/model_world_size_${N_GPUS}_rank_0.pt" ] && [ -s "$S/data.pt" ] || { echo "[a141] 시작 체크포인트 없음: $S" >&2; exit 3; }
  cp -al "$S" "$CKB/global_step_10" && echo 10 > "$CKB/latest_checkpointed_iteration.txt"
  cp -n "$CKA/FIRST_REF_PFX.json" "$CKB/" 2>/dev/null || true
  echo "[a141] $LA/global_step_10 → $LB (하드링크; data.pt 포함)"
fi
cleaner "$CKB"; CLB=$!; keeper "$CKB" $KS; KPB=$!
# 8B: stage A's step 10 (hard-linked into B) holds ~100 GB (fp32 weights + Adam) and is never evaluated -> free it once B has its own step >= 20
( until [ "$(cat $CKB/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)" -ge 20 ]; do sleep 120; done; sleep 400; rm -rf "$CKA/global_step_10" "$KP/q8_${KN}_s${SD}_step10"; echo "[a141] freed stage-A step 10 ($CKA)" ) & FRA=$!
STOPF=$CKB/A78P_STOP; rm -f "$STOPF"; LOGF=${LOG:-$D/logs/queue_${JOBNAME:?JOBNAME}.log}   # a78p 중단 규칙 그대로: step>20 에서 cut>192 가 3스텝 연속
kt() { local c; for c in $(pgrep -P "$1"); do kt "$c"; done; kill -TERM "$1" 2>/dev/null || true; }
( c=0; last=20; while sleep 120; do
    while read -r n k; do [ "$n" -gt "$last" ] || continue; last=$n; if [ "$k" -gt "${CUT_MAX:-192}" ]; then c=$((c+1)); else c=0; fi
      [ $c -ge 3 ] || continue
      echo "[a141] STOP cut>CUT_MAX x3 at step $n" | tee -a "$LOGF"; touch "$STOPF"
      for p in $(pgrep -P $$); do [ "$p" = "$BASHPID" ] || kt "$p"; done; exit 0
    done < <(sed 's/\x1b\[[0-9;]*m//g' "$LOGF" 2>/dev/null | sed -nE 's/.*\[MC\]\[PFX\] step=([0-9]+) .*cut=([0-9]+).*/\1 \2/p')
  done ) & WTC=$!
echo "[a141] 단계 B 계보 $LB"
RC=0; train $TGB $LS "PFX_OPSD_COEF=0.25" "$CKB" || RC=$?
if [ -e "$STOPF" ]; then kill $KPB 2>/dev/null; exit 75; fi; [ $RC = 0 ] || exit $RC
for i in $(seq 40); do kill -0 $KPB 2>/dev/null || break; sleep 15; done; kill $KPB $WTC 2>/dev/null || true; echo "[a141] q8 B s$SD → $LA + $LB done (keep: $KP)"
