#!/bin/bash
# rlbt.sh — the one RLBT-family launcher (two stages on mc/run.sh SPONT_PFX). Called by scripts/exp/train.sh NAME; do not edit while a job runs it.
#   stage A: steps 1-10, teacher coef COEF_A (default 1 = unset) -> keep_hedge/<VNAME>_s<SEED>_step10
#   stage B: starts from A's global_step_10 (hard link incl. optimizer + data.pt), teacher coef COEF_B (default .25), up to LSTEPS; keeps KEEPS.
# Same commands, lineages and checkpoints as the old copies a78r / a78s / a78t / a203 / a203t / a235 (u_checks_0925) when their extra knobs
# map as: S1_TRUNC|TRUNC -> TRUNC, S1_CHI -> CHI, S1_DATA|TR_DATA -> TR_DATA, S1_KEEPS -> KEEPS, COEF_A as in a235. Only token difference to the
# a78r family: this file always passes ROLLOUT_N/LR and unsets PFX_OPSD_DIR/PFX_OPSD_NOCUT/ROLLOUT_N/LR first (a203 form; same run.sh command).
# Knobs (env): VNAME VTAG JOBNAME SEED LSTEPS KEEPS TCTX VX (trainer env PFX_*/MC_*) TR_DATA RL_PFX COEF_A COEF_B TRUNC CHI BW REPC LRV ROLLN WKEY
#   BN (blind note) CUT_MAX TB_OVERRIDE SAVE_FREQ SMOKE CONFIG_NAME MODEL_PATH (passed through) · PRINT_CMD=1 prints both stage commands, touches nothing.
#   RLBT_REPO = repo whose mc/run.sh runs (default the live repo; a staging copy for dry runs).
#   FROM=<keep_hedge name>_step<N> (12-06): no stage A; stage B starts at step N from that kept model (model only: fresh AdamW state, first resume
#   with load_contents=[model]; data order continued by PFX_DATA_SKIP=N*TB). The teacher stays MODEL_PATH (the frozen ref = base model) unless
#   VX has MC_TEACHER_PATH=<merged HF dir with config.json + *.safetensors> (12-08): frozen ref/teacher weights from there in both stages, actor
#   unchanged, lineage tag _tw<md5[:6]>. An MC_TEACHER_PATH in the caller's env is ignored (unset below); only VX sets it.
# Stop rule: after step 20, cut > CUT_MAX (default 75% of TB x ROLLN) for 3 steps in a row -> A78P_STOP, rc 75.
set -euo pipefail
case " ${VX:-} " in *" LR="*|*" ROLLOUT_N="*|*" PFX_BREAK_W="*|*" PFX_REP="*) echo "[rlbt] VX must not set LR/ROLLOUT_N/PFX_BREAK_W/PFX_REP (use LRV/ROLLN/BW/REPC)" >&2; exit 2 ;; esac
cd "${RLBT_REPO:?source scripts/exp/paths.sh}"
export PROMPT_VARIANT=${PROMPT_VARIANT:-plain} HF_HOME=${RLBT_HF_HOME:?source scripts/exp/paths.sh} VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0
D=${RLBT_WORK:?source scripts/exp/paths.sh}; KP=${RLBT_CKPT_RLBT:?source scripts/exp/paths.sh}   # configs/paths.yaml: `source scripts/exp/paths.sh` sets RLBT_*; unset = the original server
SD=${SEED:-3}; RL=${RL_PFX:-7168}; MP=${MP_OVERRIDE:-9000}; TB=${TB_OVERRIDE:-32}; SMK=$([ "${SMOKE:-}" = 1 ] && echo _smk || true)
TR=${TR_DATA:-$D/data/mc_pfx_hedge_route.parquet}; KEEPS=${KEEPS:-20 40 60 80 100}
[ -s "$TR" ] || { echo "[rlbt] no data: $TR" >&2; exit 3; }
BASEX="PFX_DISTILL=0.5 PFX_OPSD_K=32 PFX_TEACHER_CTX=${TCTX:-route} KL_COEF=0 PFX_TRUNC_R=-0.5 PFX_GUARD_ABS=0.12 ${VX:-}"
U="-u PFX_OPSD_DIR -u PFX_OPSD_NOCUT -u ROLLOUT_N -u LR -u PFX_FORK -u PFX_DISTILL -u PFX_DISTILL_SHUF -u PFX_OPSD_K -u PFX_OPSD_COEF -u PFX_TEACHER_CTX -u PFX_TEACH_POOL -u PFX_TEACH_BRIDGE -u PFX_DISTILL_CLEAN -u PFX_DISTILL_START -u PFX_DISTILL_NOTE -u PFX_KEEP -u PFX_ADV_CAP -u PFX_ONPOL -u PFX_TEACHER -u PFX_TRUNC_R -u PFX_BLIND_NOTE -u KL_COEF -u PFX_GUARD_ABS -u CKPT_DIR -u MC_TEACHER_PATH"
TP=$(printf "%s\n" $BASEX | sed -n "s/^MC_TEACHER_PATH=//p" | tail -1)   # 12-08: teacher weights dir (VX), checked before any stage
[ -z "$TP" ] || { [ -s "$TP/config.json" ] && ls "$TP"/*.safetensors >/dev/null 2>&1; } || { echo "[rlbt] MC_TEACHER_PATH needs a merged HF dir (config.json + *.safetensors): $TP" >&2; exit 3; }
CA=; [ "${COEF_A:-1}" = 1 ] || CA="PFX_OPSD_COEF=${COEF_A}"
CB="PFX_OPSD_COEF=${COEF_B:-0.25}"

lineage() {   # $1=TAG $2=STEPS $3=extra env -> lineage (= checkpoint dir name) from mc/run.sh --dry-run
  local out
  out=$(env $U $BASEX $3 ${BN:+"PFX_BLIND_NOTE=$BN"} PFX_TRUNC=${TRUNC:-zero} PFX_BREAK_W=${BW:-2} PFX_REP=${REPC:-0.25} LR=${LRV:-1e-6} ROLLOUT_N=${ROLLN:-8} LR_SCHED=constant LABEL=gold \
    CLIP_HIGH=${CHI:-0.28} MINI_BATCH=16 TRAIN_BATCH=$TB RESP_LEN=$RL MAX_PROMPT=$MP TAG=$1 CKPT_DIR=$(mktemp -d) bash mc/run.sh SPONT_PFX $SD $2 --dry-run | grep -oE "LINEAGE=[^ ]+" | head -1 || true)
  [ -n "${out#LINEAGE=}" ] || { echo "[rlbt] lineage failed" >&2; exit 2; }
  echo "${out#LINEAGE=}"
}
train() {     # $1=TAG $2=STEPS $3=extra env $4=lineage dir
  if [ -z "${PRINT_CMD:-}" ] && [ -e $4/TRAIN_DONE ] && grep -q "steps=$2 " $4/TRAIN_DONE; then
    grep -qF "DATA_TRAIN=$TR PFX_WEIGHT_KEY=${WKEY:-sample_weight} " $4/RUN_ENV.txt 2>/dev/null || { echo "[rlbt] FATAL: $4 was trained on other data/weights (RUN_ENV.txt)" >&2; cat $4/RUN_ENV.txt >&2 2>/dev/null; exit 3; }
    echo "[rlbt] $4 already at steps=$2"; return 0
  fi
  ${PRINT_CMD:+echo "[rlbt] CMD"} env $U $BASEX $3 ${BN:+"PFX_BLIND_NOTE=$BN"} VLLM_UTIL=${VLLM_UTIL:-0.4} PFX_TRUNC=${TRUNC:-zero} PFX_BREAK_W=${BW:-2} PFX_REP=${REPC:-0.25} ROLLOUT_N=${ROLLN:-8} LR_SCHED=constant REF_OFFLOAD=1 ACTOR_OFFLOAD=1 LABEL=gold PFX_WEIGHT_KEY=${WKEY:-sample_weight} LR=${LRV:-1e-6} \
    CLIP_HIGH=${CHI:-0.28} MINI_BATCH=16 TRAIN_BATCH=$TB RESP_LEN=$RL MAX_PROMPT=$MP ${CL:+"CKPT_LOAD=$CL"} DATA_VAL=$D/data/math_val_plain.parquet VERL_ENV=${RLBT_ENV_VERL:?source scripts/exp/paths.sh} \
    STAGE_KEEP="10$KS" EVAL_STEPS=0 SAVE_FREQ=${SAVE_FREQ:-$([ -n "$SMK" ] && echo 0 || echo 10)} TAG=$1 DATA_TRAIN=$TR bash mc/run.sh SPONT_PFX $SD $2
}
LS=${LSTEPS:-100}; KS=; for s in $KEEPS; do if [ "$s" -le "$LS" ]; then KS="$KS $s"; fi; done
FR=${FROM:-}; FN=${FR##*_step}; CL=
if [ -n "$FR" ]; then case "$FN" in ''|*[!0-9]*) echo "[rlbt] FROM must end in _step<N>: $FR" >&2; exit 2 ;; esac; CB="$CB PFX_DATA_SKIP=$((FN*TB))"; fi
if [ "${PRINT_CMD:-}" = 1 ]; then
  echo "[rlbt] CONFIG_NAME=${CONFIG_NAME:-countdown_6arm} MODEL_PATH=${MODEL_PATH:-default} TEACHER=${TP:-MODEL_PATH} DATA=$TR LSTEPS=$LS KEEPS=$([ -n "$FR" ] && echo "FROM=$KP/$FR(step $FN, model only)" || echo "10(A)")$KS"
  [ -n "$FR" ] || { echo "[rlbt] LA=$(lineage dapoH${VTAG:?VTAG}_r${RL}b${TB}$SMK 10 "$CA")"; train dapoH${VTAG}_r${RL}b${TB}$SMK 10 "$CA" /nonexistent; }
  CL=${FR:+[model]}; echo "[rlbt] LB=$(lineage dapoH${VTAG:?VTAG}d_r${RL}b${TB} 20 "$CB")"; train dapoH${VTAG}d_r${RL}b${TB} $LS "$CB" /nonexistent
  exit 0
fi
mkdir -p "$KP"
cleaner() {   # $1=CK : keep only the latest global_step
  ( while sleep 300; do n=$(cat "$1/latest_checkpointed_iteration.txt" 2>/dev/null) || continue; for c in "$1"/global_step_*; do [ -d "$c" ] || continue; s=${c##*_}; [ "$s" -lt "$n" ] 2>/dev/null && rm -rf "$c" && echo "[rlbt] removed old checkpoint $c (latest $n)"; done; done ) &
}
keeper() {    # $1=CK $2.. = steps to keep (model shards hard-linked, optimizer removed, .kept)
  local CK=$1; shift
  ( for s in "$@"; do [ -z "$SMK" ] || break; N=${VNAME:?VNAME}_s${SD}_step$s; [ -e $KP/$N/.kept ] && continue
      [ "$(cat $CK/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)" -gt "$s" ] && [ ! -d $CK/global_step_$s ] && { echo "[rlbt] step $s is already past - not kept"; continue; }   # 12-17: else a resumed run waits for it forever and keeps nothing later
      until [ "$(cat $CK/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)" -ge $s ] && [ -d $CK/global_step_$s/actor/huggingface ]; do sleep 30; done   # -ge: two waiting steps can arrive right after each other (ckpt_stage.sh)
      mkdir -p $KP/$N && cp -al $CK/global_step_$s/actor $KP/$N/ && rm -f $KP/$N/actor/optim_* $KP/$N/actor/extra_state_* && touch $KP/$N/.kept && echo "[rlbt] $(date +%H:%M) kept $N" ; done ) &
}

# ── stage A (skipped with FROM) ──
STA=10; [ -z "$SMK" ] || STA=2
trap 'kill ${CLA:-} ${KPA:-} ${CLB:-} ${KPB:-} ${WTC:-} 2>/dev/null || true' EXIT
LB=$(lineage dapoH${VTAG:?VTAG}d_r${RL}b${TB} 20 "$CB"); CKB=$D/checkpoints/$LB; LA=-
if [ -z "$SMK" ] && [ -s "$CKB/latest_checkpointed_iteration.txt" ]; then   # stage B already has a checkpoint: stage A is never needed again (12-17: a run moved to a new server has no stage A folder)
  echo "[rlbt] stage B resumes at step $(cat "$CKB/latest_checkpointed_iteration.txt") - stage A skipped"
elif [ -z "$FR" ]; then
LA=$(lineage dapoH${VTAG:?VTAG}_r${RL}b${TB}$SMK $STA "$CA"); CKA=$D/checkpoints/$LA; mkdir -p "$CKA"
cleaner "$CKA"; CLA=$!; keeper "$CKA" 10; KPA=$!
echo "[rlbt] stage A lineage $LA"
train dapoH${VTAG:?VTAG}_r${RL}b${TB}$SMK $STA "$CA" "$CKA"
[ -z "$SMK" ] || { echo "[rlbt] smoke stage A done — $LA"; exit 0; }
wait $KPA 2>/dev/null || true; kill $CLA 2>/dev/null || true
[ -e $CKA/TRAIN_DONE ] || [ -d $CKA/global_step_10 ] || { echo "[rlbt] no stage A output — stage B skipped" >&2; exit 4; }
fi

# ── stage B ──
mkdir -p "$CKB"
if [ -n "$FR" ] && [ ! -e "$CKB/TRAIN_DONE" ] && ! ls -d "$CKB"/global_step_* >/dev/null 2>&1; then   # FROM: kept model (no optimizer, no data.pt) as step FN
  S=$KP/$FR/actor; ls "$S"/model_world_size_*_rank_0.pt >/dev/null 2>&1 || { echo "[rlbt] no kept model: $S" >&2; exit 3; }
  mkdir -p "$CKB/global_step_$FN" && cp -al "$S" "$CKB/global_step_$FN/" && echo "$FN" > "$CKB/latest_checkpointed_iteration.txt" && echo "[rlbt] $KP/$FR → $LB (hard link, model only)"
elif [ ! -e "$CKB/TRAIN_DONE" ] && ! ls -d "$CKB"/global_step_* >/dev/null 2>&1; then   # new lineage = A's step 10 (actor + optimizer + data.pt) hard-linked; same data -> sampler state continues
  S=$CKA/global_step_10
  ls "$S"/actor/model_world_size_*_rank_0.pt >/dev/null 2>&1 && [ -s "$S/data.pt" ] || { echo "[rlbt] no start checkpoint: $S" >&2; exit 3; }
  cp -al "$S" "$CKB/global_step_10" && echo 10 > "$CKB/latest_checkpointed_iteration.txt"
  cp -n "$CKA/FIRST_REF_PFX.json" "$CKB/" 2>/dev/null || true
  echo "[rlbt] $LA/global_step_10 → $LB (hard link incl. data.pt)"
fi
cleaner "$CKB"; CLB=$!; keeper "$CKB" $KS; KPB=$!
STOPF=$CKB/A78P_STOP; rm -f "$STOPF"; LOGF=${LOG:-$D/logs/queue_${JOBNAME:?JOBNAME}.log}
kt() { local c; for c in $(pgrep -P "$1"); do kt "$c"; done; kill -TERM "$1" 2>/dev/null || true; }   # this script's descendants only
( c=0; last=20; while sleep 120; do
    while read -r n k; do [ "$n" -gt "$last" ] || continue; last=$n; if [ "$k" -gt "${CUT_MAX:-$((TB*${ROLLN:-8}*3/4))}" ]; then c=$((c+1)); else c=0; fi
      [ $c -ge 3 ] || continue
      echo "[a78p] STOP cut>50% x3 at step $n" | tee -a "$LOGF"; touch "$STOPF"
      for p in $(pgrep -P $$); do [ "$p" = "$BASHPID" ] || kt "$p"; done; exit 0
    done < <(sed 's/\x1b\[[0-9;]*m//g' "$LOGF" 2>/dev/null | sed -nE 's/.*\[MC\]\[PFX\] step=([0-9]+) .*cut=([0-9]+).*/\1 \2/p')
  done ) & WTC=$!
echo "[rlbt] stage B lineage $LB"
[ -z "$FR" ] || [ "$(cat "$CKB/latest_checkpointed_iteration.txt" 2>/dev/null)" != "$FN" ] || ls "$CKB/global_step_$FN/actor"/optim_world_size_*_rank_0.pt >/dev/null 2>&1 || CL='[model]'   # only the first resume skips optimizer/extra
RC=0; train dapoH${VTAG}d_r${RL}b${TB} $LS "$CB" "$CKB" || RC=$?
if [ -e "$STOPF" ]; then kill $KPB 2>/dev/null; exit 75; fi; [ $RC = 0 ] || exit $RC
for i in $(seq 40); do kill -0 $KPB 2>/dev/null || break; sleep 15; done; kill $KPB $WTC 2>/dev/null || true; echo "[rlbt] $VNAME s$SD → $LA + $LB done (keep: $KP)"
