#!/bin/bash
# a176 (11-06): COPY of a171_train.sh for THINKING mode (MC_THINK=1 exported; mc/run.sh adds _think to the lineage): MN=q17k (Qwen3-1.7B) | q8k (Qwen3-8B),
#   data data/pm893/<MN>/ (a176_data.py), prompt+prefix cap MP = 24576 (q17k) / 32768 (q8k); continuation RESP_LEN 7168 unchanged. Everything else identical.
# a171 (11-05, amendment 111): COPY of a170_train8b.sh; only change: MN=q17t44 accepted (Qwen3-1.7B, data data/pm893/q17t44/ = 893 problems, t=.44 + empty-first-attempt rows). For other MN identical.
# a153 (10-31): "our stack" training on the 893-problem design for Qwen3-1.7B (MN=q17) / Qwen3-8B (MN=q8) = a141_q8_train.sh / a140_q17_train.sh recipe (a78p B with VX="PFX_GUARD_ABS=9"; a78q2 GRPO+prefix) with NEW names (pm893_*) so nothing collides.
#   MODE=B   : stage A (10 steps, teacher weight 1) -> stage B (PFX_OPSD_COEF=.25 up to LSTEPS). PFX_DISTILL .5 · PFX_OPSD_K 32 · PFX_TEACHER_CTX blind · KL 0 · TRUNC zero(-0.5) · guard 9 · response 7168 · MP 9000
#   MODE=pfx : same data and values, teacher off (GRPO + fixed prefix) - one stage LSTEPS
#   common   : PROMPT_VARIANT=plain · lr 1e-6 constant · 32 problems x 8 · mini-batch 16 · clip .2/.28 · SAVE_FREQ 10 · keeps 20/40/60/100 (model pieces only, hard links) -> checkpoints/keep_pm893_<MN>/pm893_<MN>_<B|grpopfx>_s<SEED>_step<N>
#   data     : data/pm893/pm893_<MN>_B_train.parquet (a153_data.py final); SMOKE=1: 2 steps, data = SMOKE_DATA (default data/pm893/pm893_<MN>_smoke_pfx.parquet), tag _smk, SMOKE_SAVE=1 saves step 2.
# usage: JOBNAME=pm893_q17_B_s3 MN=q17 MODE=B SEED=3 [LSTEPS=100] [N_GPUS=1] [VLLM_UTIL=..] bash a153_train.sh   (queue only; same command resumes)
set -euo pipefail
cd /home/ubuntu/seungpil/metacognition-math
MN=${MN:?MN=q17|q8}; MODE=${MODE:?MODE=B|pfx}; SD=${SEED:-3}; LS=${LSTEPS:-100}; SMK=$([ "${SMOKE:-}" = 1 ] && echo _smk || true)
D=/hdd_data/seungpil/scratch; PF=pm893_$MN
case "$MN" in q17k) MDEF=$D/models/Qwen3-1.7B; UT=0.4; MP=24576 ;; q8k) MDEF=$D/models/Qwen3-8B; UT=0.5; MP=32768 ;; *) echo "MN=q17k|q8k" >&2; exit 2 ;; esac
export MC_THINK=1 PROMPT_VARIANT=plain HF_HOME=$D/hf_home VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 TMPDIR=/hdd_data/seungpil/tmp
export MODEL_PATH=${MODEL_PATH:-$MDEF}; export N_GPUS=${N_GPUS:-1}
KN=$MODE; [ "$MODE" != pfx ] || KN=grpopfx
KP=$D/checkpoints/keep_$PF; mkdir -p "$KP"; TB=32; RL=7168
case "$MODE" in
  B)   X="PFX_DISTILL=0.5 PFX_OPSD_K=32 PFX_TEACHER_CTX=blind KL_COEF=0 PFX_TRUNC_R=${TRUNC_R:--0.5} PFX_GUARD_ABS=9"; VT=pm893${MN}B ;;
  pfx) X="KL_COEF=0 PFX_TRUNC_R=${TRUNC_R:--0.5} PFX_GUARD_ABS=9";                                                  VT=pm893${MN}P ;;
  *) echo "MODE=B|pfx" >&2; exit 2 ;;
esac
TR=$D/data/pm893/$MN/${PF}_B_train.parquet; [ -z "$SMK" ] || TR=${SMOKE_DATA:-$D/data/pm893/$MN/${PF}_smoke_pfx.parquet}
[ -s $TR ] || { echo "[a153] data missing: $TR" >&2; exit 3; }
U="-u PFX_FORK -u PFX_DISTILL -u PFX_DISTILL_SHUF -u PFX_OPSD_K -u PFX_OPSD_COEF -u PFX_TEACHER_CTX -u PFX_TEACH_POOL -u PFX_TEACH_BRIDGE -u PFX_DISTILL_CLEAN -u PFX_DISTILL_START -u PFX_DISTILL_NOTE -u PFX_KEEP -u PFX_ADV_CAP -u PFX_ONPOL -u PFX_TEACHER -u PFX_TRUNC_R -u PFX_BLIND_NOTE -u KL_COEF -u PFX_GUARD_ABS -u CKPT_DIR"

lineage() {   # $1=TAG $2=STEPS $3=extra env -> lineage name
  local out
  out=$(env $U $X $3 PFX_TRUNC=zero PFX_BREAK_W=2 PFX_REP=0.25 LR_SCHED=constant LABEL=gold \
    CLIP_HIGH=0.28 MINI_BATCH=16 TRAIN_BATCH=$TB RESP_LEN=$RL MAX_PROMPT=$MP TAG=$1 CKPT_DIR=$(mktemp -d) bash mc/run.sh SPONT_PFX $SD $2 --dry-run | grep -oE "LINEAGE=[^ ]+" | head -1 || true)
  [ -n "${out#LINEAGE=}" ] || { echo "[a153] lineage failed" >&2; exit 2; }
  echo "${out#LINEAGE=}"
}
train() {     # $1=TAG $2=STEPS $3=extra env $4=lineage dir (CK)
  [ -e $4/TRAIN_DONE ] && grep -q "steps=$2 " $4/TRAIN_DONE && { echo "[a153] $4 already steps=$2 done"; return 0; }
  env $U $X $3 VLLM_UTIL=${VLLM_UTIL:-$UT} PFX_TRUNC=zero PFX_BREAK_W=2 PFX_REP=0.25 LR_SCHED=constant REF_OFFLOAD=1 ACTOR_OFFLOAD=1 LABEL=gold PFX_WEIGHT_KEY=sample_weight LR=1e-6 \
    CLIP_HIGH=0.28 MINI_BATCH=16 TRAIN_BATCH=$TB RESP_LEN=$RL MAX_PROMPT=$MP DATA_VAL=$D/data/math_val_plain.parquet VERL_ENV=/hdd_data/seungpil/envs/verl09 \
    EVAL_STEPS=0 SAVE_FREQ=${SAVE_FREQ:-$([ -z "$SMK" ] && echo 10 || { [ "${SMOKE_SAVE:-}" = 1 ] && echo 2 || echo 0; })} TAG=$1 DATA_TRAIN=$TR bash mc/run.sh SPONT_PFX $SD $2
}
cleaner() {   # $1=CK : keep only the newest step
  ( while sleep 300; do n=$(cat "$1/latest_checkpointed_iteration.txt" 2>/dev/null) || continue; for c in "$1"/global_step_*; do [ -d "$c" ] || continue; s=${c##*_}; [ "$s" -lt "$n" ] 2>/dev/null && rm -rf "$c" && echo "[a153] old checkpoint deleted $c (latest $n)"; done; done ) &
}
keeper() {    # $1=CK $2.. = steps to keep (model pieces only, hard links, optimizer removed, .kept)
  local CK=$1; shift
  ( for s in "$@"; do [ -z "$SMK" ] || break; N=${PF}_${KN}_s${SD}_step$s; [ -e $KP/$N/.kept ] && continue
      until [ "$(cat $CK/latest_checkpointed_iteration.txt 2>/dev/null)" = $s ] && [ -d $CK/global_step_$s/actor/huggingface ]; do sleep 30; done
      sleep 60; mkdir -p $KP/$N && cp -al $CK/global_step_$s/actor $KP/$N/ && rm -f $KP/$N/actor/optim_* $KP/$N/actor/extra_state_* && touch $KP/$N/.kept && echo "[a153] $(date +%H:%M) kept $N" ; done ) &
}
KS=; for s in 20 40 60 100; do if [ "$s" -le "$LS" ]; then KS="$KS $s"; fi; done

if [ "$MODE" != B ]; then   # ── single stage (pfx) ──
  ST=$LS; [ -z "$SMK" ] || ST=2
  TG=${VT}_r${RL}b${TB}$SMK; L=$(lineage $TG $ST ""); CK=$D/checkpoints/$L; mkdir -p "$CK"; echo "[a153] $MODE lineage $L"
  cleaner "$CK"; CL=$!; keeper "$CK" $KS; KP1=$!
  trap 'kill $CL $KP1 2>/dev/null || true' EXIT
  train $TG $ST "" "$CK"
  [ -z "$SMK" ] || { echo "[a153] smoke $MODE 2 steps done - $L"; exit 0; }
  for i in $(seq 40); do kill -0 $KP1 2>/dev/null || break; sleep 15; done; echo "[a153] $PF $MODE s$SD -> $L done (keep: $KP)"; exit 0
fi

# ── MODE=B stage A (= a78p) ──
STA=10; [ -z "$SMK" ] || STA=2
TGA=dapoH${VT}_r${RL}b${TB}$SMK; LA=$(lineage $TGA $STA ""); CKA=$D/checkpoints/$LA; mkdir -p "$CKA"
cleaner "$CKA"; CLA=$!; keeper "$CKA" 10; KPA=$!
trap 'kill $CLA $KPA ${CLB:-} ${KPB:-} ${WTC:-} ${FRA:-} 2>/dev/null || true' EXIT
echo "[a153] stage A lineage $LA"
train $TGA $STA "" "$CKA"
[ -z "$SMK" ] || { echo "[a153] smoke stage A 2 steps done - $LA"; exit 0; }
wait $KPA 2>/dev/null || true; kill $CLA 2>/dev/null || true
[ -e $CKA/TRAIN_DONE ] || [ -d $CKA/global_step_10 ] || { echo "[a153] stage A output missing - stage B skipped" >&2; exit 4; }

# ── stage B ──
TGB=dapoH${VT}d_r${RL}b${TB}; LB=$(lineage $TGB 20 "PFX_OPSD_COEF=0.25"); CKB=$D/checkpoints/$LB; mkdir -p "$CKB"
if [ ! -e "$CKB/TRAIN_DONE" ] && ! ls -d "$CKB"/global_step_* >/dev/null 2>&1; then   # new lineage = stage A step 10 in full (actor+optimizer+data.pt), hard links
  S=$CKA/global_step_10
  [ -s "$S/actor/model_world_size_${N_GPUS}_rank_0.pt" ] && [ -s "$S/data.pt" ] || { echo "[a153] start checkpoint missing: $S" >&2; exit 3; }
  cp -al "$S" "$CKB/global_step_10" && echo 10 > "$CKB/latest_checkpointed_iteration.txt"
  cp -n "$CKA/FIRST_REF_PFX.json" "$CKB/" 2>/dev/null || true
  echo "[a153] $LA/global_step_10 -> $LB (hard links; data.pt included)"
fi
cleaner "$CKB"; CLB=$!; keeper "$CKB" $KS; KPB=$!
if [ "${MN:0:2}" = q8 ]; then   # 8B: stage-A step 10 (hard-linked into B) holds ~100 GB (fp32 weights + Adam) and is never evaluated -> free it once B has its own step >= 20
  ( until [ "$(cat $CKB/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)" -ge 20 ]; do sleep 120; done; sleep 400; rm -rf "$CKA/global_step_10" "$KP/${PF}_${KN}_s${SD}_step10"; echo "[a153] freed stage-A step 10 ($CKA)" ) & FRA=$!
fi
STOPF=$CKB/A78P_STOP; rm -f "$STOPF"; LOGF=${LOG:-$D/logs/queue_${JOBNAME:?JOBNAME}.log}   # a78p stop rule: after step 20, cut>CUT_MAX (192) on 3 steps in a row
kt() { local c; for c in $(pgrep -P "$1"); do kt "$c"; done; kill -TERM "$1" 2>/dev/null || true; }
( c=0; last=20; while sleep 120; do
    while read -r n k; do [ "$n" -gt "$last" ] || continue; last=$n; if [ "$k" -gt "${CUT_MAX:-192}" ]; then c=$((c+1)); else c=0; fi
      [ $c -ge 3 ] || continue
      echo "[a153] STOP cut>CUT_MAX x3 at step $n" | tee -a "$LOGF"; touch "$STOPF"
      for p in $(pgrep -P $$); do [ "$p" = "$BASHPID" ] || kt "$p"; done; exit 0
    done < <(sed 's/\x1b\[[0-9;]*m//g' "$LOGF" 2>/dev/null | sed -nE 's/.*\[MC\]\[PFX\] step=([0-9]+) .*cut=([0-9]+).*/\1 \2/p')
  done ) & WTC=$!
echo "[a153] stage B lineage $LB"
RC=0; train $TGB $LS "PFX_OPSD_COEF=0.25" "$CKB" || RC=$?
if [ -e "$STOPF" ]; then kill $KPB 2>/dev/null; exit 75; fi; [ $RC = 0 ] || exit $RC
for i in $(seq 40); do kill -0 $KPB 2>/dev/null || break; sleep 15; done; kill $KPB $WTC 2>/dev/null || true; echo "[a153] $PF B s$SD -> $LA + $LB done (keep: $KP)"
