#!/bin/bash
# a234 (12-03): P2 data chain = a224_chain.sh (data part only) with parameters. CPU waiter, resumable (finished parts skipped).
#   1 setup + 4 prep jobs (first attempts k4/16384/seed 7 by MODEL -> mid -> box scores (init judge) -> cuts; prio PRIO)
#   2 screen rounds (plan -> 4 screen jobs k8/16384/seed 11, until NEW=0, max 3; prio PRIO) -> final parquet + summary -> STOP.
#   No smoke, no training submit (the orchestrator does that). DRY=1: run setup only and print the job commands instead of submitting.
# Parameters (env): MODEL TG P MAXP PB OUT PRIO — defaults = P2 (B0r step 20).
# usage: nohup bash a234_chain.sh > /hdd_data/seungpil/scratch/logs/a234_chain.log 2>&1 &      ·   DRY=1 bash a234_chain.sh
set -uo pipefail
D=/hdd_data/seungpil/scratch; A=$D/analysis/u_checks_0925; PY=/hdd_data/seungpil/envs/verl09/bin/python; Q=/hdd_data/seungpil/queue
export MODEL=${MODEL:-$D/models/merged_TdecayB0r_s3_step20_step20} TG=${TG:-p893b0r}
export P=${P:-$D/data/$TG} MAXP=${MAXP:-8600} PB=${PB:-9000} OUT=${OUT:-$D/data/mc_pfx_round2_b0r_s3.parquet}
PRIO=${PRIO:-114}; J=$D/logs/a234_journal.md; M=$MODEL; DRY=${DRY:-0}
ENVS="MODEL=$M TG=$TG P=$P PB=$PB"
cd /home/ubuntu/seungpil/metacognition-math; export PROMPT_VARIANT=plain HF_HOME=$D/hf_home TMPDIR=/hdd_data/seungpil/tmp
log() { if [ "$DRY" = 1 ]; then echo "- DRY $*"; else echo "- $(date +%m-%d\ %H:%M) $*" | tee -a $J; fi; }
sub() { if [ "$DRY" = 1 ]; then echo "DRY submit --name $1 --priority $2 --need-mb $3 --cmd \"$4\"" >&2; echo DRY_$1; return; fi
        python scripts/local/gpu_queue.py submit --name $1 --priority $2 --need-mb $3 --cmd "$4" | grep -oE "\] [0-9]+_[0-9a-f]+" | cut -c3-; }
# wait until file $2 exists (non-empty) or job $1 ends without it -> 1
waitf() { while [ ! -s "$2" ]; do if [ -n "$1" ] && { [ -e $Q/failed/$1.json ] || [ -e $Q/done/$1.json ]; }; then sleep 30; [ -s "$2" ] && return 0; return 1; fi; sleep 120; done; }
die() { log "STOP: $*"; exit 1; }
[ -s $M/model.safetensors ] || die "model missing: $M"
log "a234 start: MODEL=$M TG=$TG P=$P MAXP=$MAXP PB=$PB OUT=$OUT PRIO=$PRIO"

$PY $A/a234_data.py setup || die "setup failed"
declare -A JID
for g in 0 1 2 3; do [ -s $P/${TG}_pfx_$g.summary.json ] || { JID[$g]=$(sub a234_prep_$g $PRIO 70000 "$ENVS bash $A/a234_prep.sh $g"); log "submitted a234_prep_$g (${JID[$g]})"; }; done
if [ "$DRY" = 1 ]; then   # later steps need prep outputs: print their templates and stop
  sub a234_scr\${r}_\${g} $PRIO 70000 "$ENVS bash $A/a234_screen.sh \${r} \${g}" > /dev/null
  echo "DRY plan  : TG=$TG P=$P MAXP=$MAXP OUT=$OUT $PY $A/a234_data.py plan $M \${r}   (r=1..3 until NEW=0; screen parts g=0..3 with non-empty sel)" >&2
  echo "DRY final : TG=$TG P=$P MAXP=$MAXP OUT=$OUT $PY $A/a234_data.py final $M > $D/logs/a234_final.log" >&2
  exit 0
fi
for g in 0 1 2 3; do waitf "${JID[$g]:-}" $P/${TG}_pfx_$g.summary.json || die "a234_prep_$g failed (logs/queue_a234_prep_$g.log)"; done
log "prep done (pool k4/16384 by $M -> mid -> box scores (init judge) -> cuts) -> $P/${TG}_pfx_g"

for r in 1 2 3; do
  if [ ! -e $P/${TG}_scr${r}_0.sel.json ]; then
    n=$($PY $A/a234_data.py plan $M $r 2>&1 | tee -a $D/logs/a234_plan.log | grep -oE "^NEW [0-9]+" | cut -d' ' -f2)
    log "plan round $r NEW=${n:-?}"; [ -n "$n" ] || die "plan round $r failed (logs/a234_plan.log)"; [ "$n" = 0 ] && break
  fi
  declare -A SJ=()
  for g in 0 1 2 3; do [ -s $D/eval/${TG}_scr${r}_$g/summary.json ] || SJ[$g]=$(sub a234_scr${r}_$g $PRIO 70000 "$ENVS bash $A/a234_screen.sh $r $g"); done
  for g in 0 1 2 3; do
    n=$($PY -c "import json;print(len(json.load(open('$P/${TG}_scr${r}_$g.sel.json'))))"); [ "$n" = 0 ] && continue
    waitf "${SJ[$g]:-}" $D/eval/${TG}_scr${r}_$g/summary.json || die "a234_scr${r}_$g failed"
  done
  log "screen round $r done"
done

[ -s ${OUT%.parquet}.summary.json ] || { $PY $A/a234_data.py final $M > $D/logs/a234_final.log 2>&1 || die "final failed (logs/a234_final.log)"; }
rows=$($PY -c "import json;print(json.load(open('${OUT%.parquet}.summary.json'))['new']['rows'])")
log "final: $OUT rows=$rows (summary ${OUT%.parquet}.summary.json)"
[ "$rows" -ge 600 ] || log "WARN only $rows rows (< 600, a224 would not train on this)"
log "a234 data chain done — STOP (training is submitted by the orchestrator); du: $(du -sh $P | cut -f1)"
