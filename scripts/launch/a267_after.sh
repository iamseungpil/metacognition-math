#!/bin/bash
# a267_after.sh (12-13): start one experiment row when another training job has finished (a GPU dependency, not a data dependency).
#   usage: a267_after.sh WAIT_JOB ROW PV KIND LOC
#     WAIT_JOB = queue job name to wait for (state done); ROW = experiments.tsv row to submit; PV KIND LOC = arguments of a267_eval_wait.sh for ROW.
#   When WAIT_JOB is done: submit ROW (scripts/exp/train.sh --submit), raise its pending priority to START_PRI (default 199 = above the evaluations,
#   so it takes the next GPU that becomes free), start the evaluation waiter of ROW. WAIT_JOB failed/aborted/cancelled: one line, nothing submitted.
#   start: nohup setsid bash scripts/launch/a267_after.sh rl_W_rlsd_s3_L200 rl_W_sdpo_s3_L200 base_boxed pub W200_sdpo_s3 >> /hdd_data/seungpil/scratch/logs/a267_after_rl_W_sdpo_s3_L200.log 2>&1 < /dev/null &
set -uo pipefail
WJ=${1:?WAIT_JOB}; ROW=${2:?ROW}; PV=${3:?PV}; KIND=${4:?KIND}; LOC=${5:?LOC}; Q=${QUEUE:-/hdd_data/seungpil/queue}; SP=${START_PRI:-199}
cd /home/ubuntu/seungpil/metacognition-math
say() { echo "$(date +%m-%d_%H:%M) [a267 after $ROW] $*"; }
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
while :; do st=$(jobstate "$WJ")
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
        d["priority"]=int(sys.argv[3]); t=f+".tmp"; json.dump(d,open(t,"w")); os.replace(t,f); print(f"[a267 after] {sys.argv[1]} -> priority {sys.argv[3]}")
PYX
TRAIN_PRI=141 nohup setsid bash scripts/launch/a267_eval_wait.sh "$ROW" "$PV" "$KIND" "$LOC" >> /hdd_data/seungpil/scratch/logs/a266_wait_$ROW.log 2>&1 < /dev/null &
say "evaluation waiter started for $ROW"
