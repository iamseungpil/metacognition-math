#!/bin/bash
# a224 (11-21): CPU waiter for the round-refresh experiment (round 2). Resumable (finished parts skipped).
#   1 setup + 4 prep jobs (first attempts k4/16384 by step-20 model -> mid -> box scores -> cuts; prio 103)
#   2 screen rounds (plan -> 4 screen jobs, until NEW=0, max 3; prio 103) -> final parquet + summary (stop if < 600 rows)
#   4 smoke on the round-2 data (SMOKE=1, prio 104) -> full run rl_TroundR2L30k100W20_s3_L20 (prio 104) -> eval waiter (a220b, steps 10 20)
# usage: nohup bash a224_chain.sh > /hdd_data/seungpil/scratch/logs/a224_chain.log 2>&1 &
set -uo pipefail
D=/hdd_data/seungpil/scratch; P=$D/data/p893rd2; A=$D/analysis/u_checks_0925; PY=/hdd_data/seungpil/envs/verl09/bin/python
Q=/hdd_data/seungpil/queue; J=$D/logs/a224_journal.md; TG=p893rd2; V=TroundR2L30k100W20
M=$D/models/merged_TdecayL30k100W20_s3_step20_step20; OUT=$D/data/mc_pfx_round2_s3.parquet
cd /home/ubuntu/seungpil/metacognition-math; export PROMPT_VARIANT=plain HF_HOME=$D/hf_home TMPDIR=/hdd_data/seungpil/tmp
log() { echo "- $(date +%m-%d\ %H:%M) $*" | tee -a $J; }
sub() { python scripts/local/gpu_queue.py submit --name $1 --priority $2 --need-mb $3 --cmd "$4" | grep -oE "\] [0-9]+_[0-9a-f]+" | cut -c3-; }
# wait until file $2 exists (non-empty) or job $1 ends without it -> 1
waitf() { while [ ! -s "$2" ]; do if [ -n "$1" ] && { [ -e $Q/failed/$1.json ] || [ -e $Q/done/$1.json ]; }; then sleep 30; [ -s "$2" ] && return 0; return 1; fi; sleep 120; done; }
die() { log "STOP: $*"; exit 1; }

$PY $A/a224_data.py setup
declare -A JID
for g in 0 1 2 3; do [ -s $P/${TG}_pfx_$g.summary.json ] || { JID[$g]=$(sub a224_prep_$g 103 70000 "bash $A/a224_prep.sh $g"); log "submitted a224_prep_$g (${JID[$g]})"; }; done
for g in 0 1 2 3; do waitf "${JID[$g]:-}" $P/${TG}_pfx_$g.summary.json || die "a224_prep_$g failed (logs/queue_a224_prep_$g.log)"; done
log "prep done (pool k4/16384 step-20 -> mid -> box scores (init judge) -> cuts) -> $P/${TG}_pfx_g"

for r in 1 2 3; do
  if [ ! -e $P/${TG}_scr${r}_0.sel.json ]; then
    n=$($PY $A/a224_data.py plan $M $r 2>&1 | tee -a $D/logs/a224_plan.log | grep -oE "^NEW [0-9]+" | cut -d' ' -f2)
    log "plan round $r NEW=${n:-?}"; [ -n "$n" ] || die "plan round $r failed (logs/a224_plan.log)"; [ "$n" = 0 ] && break
  fi
  declare -A SJ=()
  for g in 0 1 2 3; do [ -s $D/eval/${TG}_scr${r}_$g/summary.json ] || SJ[$g]=$(sub a224_scr${r}_$g 103 70000 "bash $A/a224_screen.sh $r $g"); done
  for g in 0 1 2 3; do
    n=$($PY -c "import json;print(len(json.load(open('$P/${TG}_scr${r}_$g.sel.json'))))"); [ "$n" = 0 ] && continue
    waitf "${SJ[$g]:-}" $D/eval/${TG}_scr${r}_$g/summary.json || die "a224_scr${r}_$g failed"
  done
  log "screen round $r done"
done

[ -s ${OUT%.parquet}.summary.json ] || { $PY $A/a224_data.py final $M > $D/logs/a224_final.log 2>&1 || die "final failed (logs/a224_final.log)"; }
rows=$($PY -c "import json;print(json.load(open('${OUT%.parquet}.summary.json'))['new']['rows'])")
log "final: $OUT rows=$rows (summary ${OUT%.parquet}.summary.json)"
[ "$rows" -ge 600 ] || die "only $rows rows (< 600): no training"

VXS='PFX_GUARD_ABS=9 PFX_TRUNC_R=0 MC_LEAN_LOGITS=1 MC_ENT_CHUNK=1 PFX_OPSD_K=100'
RUN="cd /home/ubuntu/seungpil/metacognition-math && TMPDIR=/hdd_data/seungpil/tmp DEC=30 RL_PFX=20480 SEED=3 CUT_MAX=999 TCTX=blind VNAME=$V VTAG=rd2k100dc30w20 VX=\"$VXS\""
SL=$D/logs/queue_a224_smoke.log
if ! grep -q "\[a224\] smoke 2스텝 끝" $SL 2>/dev/null; then
  sj=$(sub a224_smoke 104 75000 "export LSTEPS=20; $RUN SMOKE=1 JOBNAME=a224_smoke bash $A/a224_round.sh"); log "submitted a224_smoke ($sj)"
  until [ -e $Q/done/$sj.json ] || [ -e $Q/failed/$sj.json ]; do sleep 120; done
  grep -q "\[a224\] smoke 2스텝 끝" $SL || die "smoke failed (logs/queue_a224_smoke.log)"
fi
log "smoke ok: $(grep -oE 'step:2 .*' $SL | grep -oE 'response_length/mean:[0-9.]+|critic/score/mean:[0-9.-]+' | tr '\n' ' ')"
rm -rf $D/checkpoints/mc_SPONT_PFX_gold_s3_r20480_*_dapoHrd2k100dc30w20_r20480b32_smk

N=rl_${V}_s3_L20
if [ ! -e $D/checkpoints/keep_hedge/${V}_s3_step20/.kept ]; then
  fj=$(sub $N 104 75000 "export LSTEPS=20; $RUN JOBNAME=$N bash $A/a224_round.sh"); log "submitted $N ($fj)"
fi
nohup bash $A/a220b_eval_wait.sh $V 3 "10 20" > $D/logs/a224_eval_wait.log 2>&1 &
log "eval waiter started (pid $!, log logs/a224_eval_wait.log): sel_/f_${V}_s3_step10/20"
