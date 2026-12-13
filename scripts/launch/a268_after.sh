#!/bin/bash
# a268_after.sh (12-13): COPY of a267_after.sh with two additions, for the low-priority analysis rows (20 steps):
#   A1 WAIT_JOB may be "-" : no dependency, submit ROW at once.
#   A2 EVAL_TRAIN_PRI (default 141) = the TRAIN_PRI given to the evaluation waiter (its start check: EVAL_PBASE - 45 > TRAIN_PRI).
#   usage: a268_after.sh WAIT_JOB|- ROW PV KIND LOC
#     WAIT_JOB = queue job name to wait for (state done); ROW = experiments.tsv row to submit; PV KIND LOC = arguments of a267_eval_wait.sh for ROW.
#   When WAIT_JOB is done: submit ROW (scripts/exp/train.sh --submit), set its pending priority to START_PRI (default 199), start the evaluation
#   waiter of ROW (it inherits EVAL_PBASE, S4, S16, KEEP_FOREVER from this environment). WAIT_JOB failed/aborted/cancelled: one line, nothing submitted.
#   analysis rows (one at a time, below every evaluation of the main arms' early steps, above the fillers at 120):
#     START_PRI=125 EVAL_TRAIN_PRI=125 EVAL_PBASE=175 S4="10 20" S16="20" KEEP_FOREVER=0 nohup setsid bash scripts/launch/a268_after.sh - rl_W_ctrl_s3_L20 base_boxed rlbt W_ctrl_s3 >> /hdd_data/seungpil/scratch/logs/a268_after_rl_W_ctrl_s3_L20.log 2>&1 < /dev/null &
set -uo pipefail
WJ=${1:?WAIT_JOB}; ROW=${2:?ROW}; PV=${3:?PV}; KIND=${4:?KIND}; LOC=${5:?LOC}; Q=${QUEUE:-/hdd_data/seungpil/queue}; SP=${START_PRI:-199}
cd /home/ubuntu/seungpil/metacognition-math
say() { echo "$(date +%m-%d_%H:%M) [a268 after $ROW] $*"; }
jobstate() { python3 - "$1" "$Q" <<'PYX'
import json,glob,sys
for st in ("running","pending","done","failed","aborted","cancelled"):
    for f in glob.glob(f"{sys.argv[2]}/{st}/*.json"):
        try: j=json.load(open(f))
        except Exception: continue
        if j.get("name")==sys.argv[1]: print(st); sys.exit()
print("")
PYX
}
[ -z "$(jobstate "$ROW")" ] || { say "$ROW is already in the queue ($(jobstate "$ROW")) - nothing to do"; exit 0; }
say "waiting for $WJ (now: $(jobstate "$WJ"))"
while :; do [ "$WJ" = - ] && break; st=$(jobstate "$WJ")
  case "$st" in done) break ;; failed|aborted|cancelled) say "$WJ is $st - $ROW NOT submitted (decide by hand)"; exit 1 ;; esac
  sleep 300
done
say "$WJ done -> submit $ROW"
bash scripts/exp/train.sh "$ROW" --submit 2>&1 | grep -E "submit\]|rror" | cut -c1-140
python3 - "$ROW" "$Q" "$SP" <<'PYX'
import glob,json,os,sys
for f in glob.glob(f"{sys.argv[2]}/pending/*.json"):
    d=json.load(open(f))
    if d.get("name")==sys.argv[1]:
        d["priority"]=int(sys.argv[3]); t=f+".tmp"; json.dump(d,open(t,"w")); os.replace(t,f); print(f"[a268 after] {sys.argv[1]} -> priority {sys.argv[3]}")
PYX
TRAIN_PRI=${EVAL_TRAIN_PRI:-141} nohup setsid bash scripts/launch/a267_eval_wait.sh "$ROW" "$PV" "$KIND" "$LOC" >> /hdd_data/seungpil/scratch/logs/a266_wait_$ROW.log 2>&1 < /dev/null &
say "evaluation waiter started for $ROW"
