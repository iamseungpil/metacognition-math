#!/bin/bash
# a211 (11-11): 20k / class-weighted rerun for Qwen3-1.7B thinking (MN=q17k, default) - also used by a212 for Qwen3-8B (MN=q8k). Prepared, not started.
#   1 data   : finish the first-attempt data exactly as a176_chain.sh does (thr -> cut -> assign -> <=4 screen rounds on GPU -> final -> fill),
#              skipped when data/pm893/<MN>/pm893_<MN>_report.json has empty_rows. 8B: the data are NOT there (the q8k attempts a176_gen_q8k_s* are held in
#              queue/held_1107_q8k); this script then waits for them (WAIT_DATA=1) - see a212.
#   2 weights: a211_weighted.py -> pm893_<MN>_pub_train_w3200[_maxp<N>].parquet (a207 method on this model's problem set)
#   3 train  : RLBT (a211_train20k.sh MODE=B) + no-teacher control (MODE=pfx) + GRPO/RLRT/RLSD/SDPO-EMA (a176_pub_train.sh, RESP_LEN 20480, weighted data,
#              same A130_EXTRA as the 4B queue cmds), 100 steps, priority PT (default 101). 8B: 2-GPU pairs (a171_submit_pair.sh), at most 2 active.
#   4 evals  : per kept step 20/40/60/100: sel_ (a157, MC_THINK=1) then f_ (a176_eval.sh; wide at 100), priority PE (default 101) - as a176_chain.
#   CTX_POLICY=cutresp|cutprefix is REQUIRED (prefix cap + 20,480 > 40,960 positions; see a211_train20k.sh header).
# Pair-SFT is not rerun (a210 not written: Pair-SFT has no RL response cap and is trained on pairs, not on the weighted sampler).
# usage: MN=q17k CTX_POLICY=cutresp setsid nohup bash a211_q17_20k.sh >> /hdd_data/seungpil/scratch/logs/a211_q17k.log 2>&1 < /dev/null &   DRY=1 -> plan only
set -uo pipefail
cd /home/ubuntu/seungpil/metacognition-math
MN=${MN:-q17k}; PT=${PT:-101}; PE=${PE:-101}; D=/hdd_data/seungpil/scratch; A=$D/analysis/u_checks_0925; P=$D/data/pm893/$MN; LG=$D/logs
PY=/hdd_data/seungpil/envs/verl09/bin/python; Q=/hdd_data/seungpil/envs/simplerl/bin/python
case "$MN" in q17k) M=$D/models/Qwen3-1.7B; SB=24576; NG=1 ;; q8k) M=$D/models/Qwen3-8B; SB=30720; NG=2 ;; *) exit 2 ;; esac
case "${CTX_POLICY:-}" in cutresp) MAXP=0 ;; cutprefix) MAXP=$((40960 - ${RL_PFX:-20480} - 256)) ;; *) echo "set CTX_POLICY=cutresp|cutprefix" >&2; exit 2 ;; esac
SFX=; [ $MAXP = 0 ] || SFX=_maxp$MAXP
export TMPDIR=/hdd_data/seungpil/tmp HF_HOME=$D/hf_home MC_THINK=1 PROMPT_VARIANT=plain
DP="env CUDA_VISIBLE_DEVICES= MC_THINK=1 $PY $A/a176_data.py"
say() { echo "$(date +%m-%d_%H:%M) [a211 $MN] $*"; }
jobstate() { python3 - "$1" <<'PYX'
import json,glob,sys
for st in ("pending","running","done","failed","aborted","cancelled"):
    for f in glob.glob(f"/hdd_data/seungpil/queue/{st}/*.json"):
        try: j=json.load(open(f))
        except Exception: continue
        if j.get("name")==sys.argv[1]: print(st if st in ("pending","running") else f"{st}:{j.get('exit_code')}"); sys.exit()
print("")
PYX
}
subonce() { [ -z "$(jobstate $1)" ] || { say "$1 already there ($(jobstate $1)) - skip"; return 0; }
  [ "${DRY:-0}" = 1 ] && { echo "DRY submit $1 p$2 :: ${4:0:260}"; return 0; }
  if [ "${5:-1}" = 2 ]; then bash $A/a171_submit_pair.sh $1 $2 $3 "$4" > /dev/null < /dev/null; else $Q scripts/local/gpu_queue.py submit --name $1 --priority $2 --need-mb $3 --cmd "$4" > /dev/null < /dev/null; fi && say "submitted $1 (p$2, ${5:-1} GPU)"; }
waitjob() { [ "${DRY:-0}" = 1 ] && return 0; until [[ "$(jobstate $1)" =~ ^(done|failed|aborted|cancelled) ]]; do sleep 120; done; }
okjob() { [ "${DRY:-0}" = 1 ] || [ "$(jobstate $1)" = "done:0" ]; }

# ── 1 data (copy of a176_chain.sh data block; box jobs a176_<MN>_box_g* reused when done) ──
if ! grep -qs empty_rows $P/pm893_${MN}_report.json; then
  if [ ! -s $P/select.json ]; then say "attempts/select missing (8B: release queue/held_1107_q8k or run a176_chain data stage first)"; [ "${DRY:-0}" = 1 ] || until [ -s $P/select.json ]; do sleep 1800; done; fi
  for g in 0 1 2 3; do subonce a176_${MN}_box_g$g $PT 70000 "MN=$MN MODEL=$M bash $A/a176_prep.sh $g"; done
  for g in 0 1 2 3; do waitjob a176_${MN}_box_g$g; okjob a176_${MN}_box_g$g || { say "box g$g failed"; exit 3; }; done
  if [ "${DRY:-0}" != 1 ]; then
    [ -s $P/thr.json ] || $DP thr $MN 2>&1 | grep -a THR
    $DP cut $MN 2>&1 | grep -a "cut ok\|Error"; $DP assign $MN 2>&1 | grep -a "ASSIGN\|already" | cut -c1-600
    r=1; while [ $r -le 4 ]; do
      out=$($DP plan $MN $r 2>&1); N=$(echo "$out" | grep -ao 'NEW=[0-9]*' | tail -1 | cut -d= -f2); [ -n "$N" ] || { say "plan $r failed"; exit 4; }
      [ "$N" = 0 ] && break
      for g in 0 1 2 3; do subonce a176_${MN}_scr${r}_g$g $PT 70000 "MC_THINK=1 MC_PREFIX_BUDGET=$SB MN=$MN MODEL=$M bash $A/a153_screen.sh $r $g"; done
      for g in 0 1 2 3; do waitjob a176_${MN}_scr${r}_g$g; okjob a176_${MN}_scr${r}_g$g || { say "screen $r g$g failed"; exit 5; }; done
      r=$((r + 1)); done
    $DP final $MN 2>&1 | grep -a "FINAL" | cut -c1-800; [ -s $P/pm893_${MN}_B_train.parquet ] || { say "final B set missing"; exit 6; }
    $DP fill $MN 2>&1 | grep -a "a171\|Error"; grep -qs empty_rows $P/pm893_${MN}_report.json || { say "fill failed"; exit 7; }
  else echo "DRY data: thr/cut/assign/screen rounds (a176_${MN}_scr<r>_g0-3, GPU)/final/fill"; fi
fi
# ── 2 weighted baseline data (+ prefix filter for cutprefix) ──
W=$P/pm893_${MN}_pub_train_w3200$SFX.parquet; BT=$P/pm893_${MN}_B_train$SFX.parquet
if [ "${DRY:-0}" = 1 ]; then echo "DRY data: $PY a211_weighted.py $MN $([ $MAXP = 0 ] || echo --maxp $MAXP) -> $W"
else [ -s $W ] || env CUDA_VISIBLE_DEVICES= $PY $A/a211_weighted.py $MN $([ $MAXP = 0 ] || echo --maxp $MAXP) || exit 8; fi
# ── 3 training ──
X130G="A130_EXTRA='actor_rollout_ref.actor.self_distillation.full_logit_distillation=False'"
X130E="A130_EXTRA='actor_rollout_ref.actor.entropy_from_logits_with_chunking=True actor_rollout_ref.actor.entropy_checkpointing=True'"
pubcmd() { echo "export STEPS=100; cd $A && MODEL_PATH=$M N_GPUS=$NG PUB_DATA=$W LPFX=pm893_${MN}_r20kw_ KEEP_STEPS='20 40 60 100' RLRT_EPS=0.5 PUB_THINK=true RESP_LEN=${RL_PFX:-20480} $2 ARM=$1 SEED=3 bash a176_pub_train.sh"; }
ourcmd() { echo "CTX_POLICY=$CTX_POLICY RL_PFX=${RL_PFX:-20480} $([ $MAXP = 0 ] || echo DATA_OVERRIDE=$BT) N_GPUS=$NG JOBNAME=pm893_${MN}_r20k_$([ $1 = B ] && echo B || echo grpopfx)_s3 MN=$MN MODE=$1 SEED=3 LSTEPS=100 bash $A/a211_train20k.sh"; }
gate8() { [ $MN = q8k ] || return 0; [ "${DRY:-0}" = 1 ] && return 0; while :; do   # 8B: <= CAP8 active 20k pairs, /hdd_data < 82 %
    n=$(ls /hdd_data/seungpil/queue/{pending,running}/*.json 2>/dev/null | xargs -r grep -l '"name": "pm893_q8k_r20k' | xargs -r grep -L '_hold"' | wc -l)
    [ $(df --output=pcent /hdd_data | tail -1 | tr -dc 0-9) -lt 82 ] && [ $n -lt ${CAP8:-2} ] && return 0; sleep 600; done; }
gate8; subonce pm893_${MN}_r20k_B_s3 $PT 75000 "$(ourcmd B)" $NG
gate8; subonce pm893_${MN}_r20k_grpopfx_s3 $PT 75000 "$(ourcmd pfx)" $NG
for arm in grpo rlrt rlsd_paper sdpo_ema; do case $arm in grpo) x=$X130G ;; rlrt|rlsd_paper) x=$X130E ;; *) x= ;; esac
  gate8; subonce pm893_${MN}_r20kw_${arm}_s3 $PT 75000 "$(pubcmd $arm "$x")" $NG; done
# ── 4 evals (sel_ then f_, as a176_chain) ──
ev() {  # name actor_dir lineage_dir_or_empty step train_job
  local n=$1 W1=0; [ $4 -lt 100 ] || W1=1
  subonce sel_$n $PE 70000 "MC_THINK=1 bash $A/a157_sel_eval.sh $n $2"; waitjob sel_$n
  subonce f_$n $PE 70000 "PROMPT_VARIANT=plain bash $A/a176_eval.sh $n $2 $W1 $3"; }
K=$D/checkpoints/keep_pm893_${MN}_r20k
for s in 20 40 60 100; do
  for kn in B grpopfx; do ( n=pm893_${MN}_r20k_${kn}_s3_step$s; [ "${DRY:-0}" = 1 ] || until [ -e $K/$n/.kept ]; do [[ "$(jobstate pm893_${MN}_r20k_${kn}_s3)" =~ ^(failed|aborted|cancelled) ]] && exit 0; sleep 300; done; ev $n $K/$n/actor "" $s ) & done
  for arm in grpo rlrt rlsd_paper sdpo_ema; do ( C=$D/checkpoints/pub/pm893_${MN}_r20kw_${arm}_s3; n=pub_pm893_${MN}_r20kw_${arm}_s3_step$s
    [ "${DRY:-0}" = 1 ] || until [ "$(cat $C/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)" -ge $s ] && [ -s $C/global_step_$s/actor/model_world_size_${NG}_rank_$((NG - 1)).pt ]; do
      [[ "$(jobstate pm893_${MN}_r20kw_${arm}_s3)" =~ ^(failed|aborted|cancelled) ]] && exit 0; sleep 300; done
    [ "${DRY:-0}" = 1 ] || sleep 120; ev $n $C/global_step_$s/actor $C $s ) & done
done
wait; say "all $MN 20k jobs and evals submitted"
