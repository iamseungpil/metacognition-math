#!/bin/bash
# a267 (12-13): COPY of a266_eval_wait.sh with one change: the evaluation priority depends on the step, so the lowest step of every arm is
#   evaluated first (equal-step curves fill from the left; kept checkpoints leave the disk in step order):
#     4 samples : EVAL_PBASE - 2*(step/10)        (default 200: step 10 -> 198 ... step 200 -> 160)
#     16 samples: EVAL_PBASE - 5 - 2*(step/10)    (step 20 -> 191 = after the 4-sample jobs of steps <= 40 ... step 200 -> 155)
#   EVAL_PRI is no longer read. The start check compares the lowest priority (EVAL_PBASE - 45) with TRAIN_PRI.
# a266 (12-12): COPY of a265_eval_wait.sh with four fixes:
#   F1 an evaluation job found in the queue's failed/ (or cancelled/) folder is never resubmitted: one WARN line per job, the step stops counting
#      as "left" (the waiter can finish) and its models are not removed (its summary is missing).
#   F2 kept-forever steps (KEEP_FOREVER, default 20 60 100 200): once every summary of the step exists and the merged model
#      models/merged_<NAME>_step<s> is complete, the larger copies go (rlbt: keep_hedge/<NAME>/actor + keep_hedge_m/<NAME>; pub: the
#      checkpoint step dir only when s < the resume step) and only the merged model stays. The resume checkpoint
#      (rlbt lineage dir, pub latest step) is never touched, so the last step keeps its training checkpoint until removed by hand.
#   F3 evaluation priority EVAL_PRI default 110; the waiter refuses to start unless EVAL_PRI > TRAIN_PRI (default 105, the rows' prio).
#   F4 PV (plain|base_boxed) is a required argument = the prompt variant of the training run; both K=4 and K=16 go through a266_one_set_eval.sh
#      with PROMPT_VARIANT=PV (dirs f4_/f_ for plain, f4bb_/fbb_ for base_boxed).
#   QUEUE (default /hdd_data/seungpil/queue) only for testing the F1 logic with a fake queue dir.
# a265 (12-12) D6: evaluation waiter for one 200-step arm. Start one per arm at submission; idempotent and resumable (state = files + queue only).
#   When a kept checkpoint of step s appears:
#     - every step in S4  : 5 sets (aime24 aime25 aime26 hmmt25 hmmt26) with 4 samples/problem
#     - steps in S16      : the same 5 sets with 16 samples
#     - when all summaries of s exist and s is not in KEEP_FOREVER: delete s's kept model, keep_hedge_m/<NAME> and models/merged_<NAME>_step<s>.
#   NAME = <VNAME>_s<seed>_step<s> (rlbt) or pub_<lineage>_step<s> (pub). Job names ev4[bb]_<NAME>_<set> / ev[bb]_<NAME>_<set>.
#   Never deletes what the trainer resumes from:
#     rlbt: only keep_hedge/<NAME>/actor is removed (a hard-linked copy; the lineage dir checkpoints/<lineage> is never touched) and keep_hedge/<NAME>/.kept stays,
#           so rlbt.sh's keeper skips that step after a restart instead of waiting for it forever.
#     pub : only checkpoints/pub/<lineage>/global_step_<s> with s < latest_checkpointed_iteration.txt.
# usage: a266_eval_wait.sh [--dry] JOB PV rlbt <VNAME>_s<seed>   |   a266_eval_wait.sh [--dry] JOB PV pub <lineage>
#   JOB = the training job name in the queue (tsv name); when it is failed/aborted/cancelled/done, steps that never appeared are dropped.
#   --dry: one pass, print what would be submitted/deleted, change nothing. EVAL_ROOT (default $D/eval) only for testing the logic.
#   start: setsid nohup bash scripts/launch/a266_eval_wait.sh rl_V_rlbt_s3_L200 plain rlbt V_rlbt_s3 >> /hdd_data/seungpil/scratch/logs/a266_wait_rl_V_rlbt_s3_L200.log 2>&1 < /dev/null &
set -uo pipefail
DRY=0; [ "${1:-}" = --dry ] && { DRY=1; shift; }
JOB=${1:?JOB}; PV=${2:?PV}; KIND=${3:?rlbt|pub}; LOC=${4:?LOC}
case $PV in plain) VT= ;; base_boxed) VT=bb ;; *) echo "[a267 wait] PV must be plain|base_boxed" >&2; exit 2 ;; esac
D=/hdd_data/seungpil/scratch; KP=$D/checkpoints/keep_hedge; KM=$D/checkpoints/keep_hedge_m; R=${EVAL_ROOT:-$D/eval}; Q=${QUEUE:-/hdd_data/seungpil/queue}
L=/home/ubuntu/seungpil/metacognition-math/scripts/launch; PYQ=/hdd_data/seungpil/envs/simplerl/bin/python
S4=${S4:-"10 20 30 40 50 60 70 80 90 100 120 140 160 180 200"}; S16=${S16:-"20 60 100 200"}; KEEP_FOREVER=${KEEP_FOREVER:-"20 60 100 200"}
SETS="aime24 aime25 aime26 hmmt25 hmmt26"; PBASE=${EVAL_PBASE:-200}; PRI=$((PBASE - 45)); TPRI=${TRAIN_PRI:-105}   # a267: PRI here = the lowest priority this waiter can give (step 200, 16 samples)
[ "$PRI" -gt "$TPRI" ] || { echo "[a267 wait] lowest evaluation priority $PRI must be above the training priority $TPRI" >&2; exit 2; }
cd /home/ubuntu/seungpil/metacognition-math
say() { echo "$(date +%m-%d_%H:%M) [a267 wait $LOC] $*"; }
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
in_list() { case " $2 " in *" $1 "*) return 0 ;; esac; return 1; }
act_of() {    # $1=step -> echo "NAME ACTOR_DIR" if the kept model of that step is complete, else nothing
  local s=$1 N A
  if [ "$KIND" = rlbt ]; then N=${LOC}_step$s; A=$KP/$N/actor
    [ -e $KP/$N/.kept ] && [ -s $A/model_world_size_1_rank_0.pt ] && echo "$N $A"
  else N=pub_${LOC}_step$s; A=$D/checkpoints/pub/$LOC/global_step_$s/actor
    [ "$(cat $D/checkpoints/pub/$LOC/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)" -ge $s ] && ls $A/model_world_size_*_rank_0.pt >/dev/null 2>&1 && [ -d $A/huggingface ] && echo "$N $A"
  fi
}
cleared() {   # $1=step: the model copies of that step were already removed by this waiter
  if [ "$KIND" = rlbt ]; then [ -e $KP/${LOC}_step$1/.kept ] && [ ! -e $KP/${LOC}_step$1/actor ]
  else [ -e $D/checkpoints/pub/$LOC/.a265_cleared_$1 ] || [ -e $D/checkpoints/pub/$LOC/.a266_cleared_$1 ]; fi
}
merged_ok() { local m=$D/models/merged_$1_step$2; [ -s $m/config.json ] && ls $m/*.safetensors >/dev/null 2>&1; }
declare -A SEEN WARNED
FAILED=0      # failed/cancelled eval jobs met in this pass (F1)
sub() {       # $1=jobname $2=cmd ; skips when the job exists in pending/running/done; never resubmits a failed/cancelled job (F1)
  local st; st=$(jobstate "$1")
  if [[ "$st" =~ ^(failed|cancelled)$ ]]; then
    FAILED=$((FAILED + 1)); [ -n "${WARNED[$1]:-}" ] || { WARNED[$1]=1; say "WARN $1 is in $st/ - not resubmitted (check its log; move its json back to pending/ by hand to retry)"; }; return
  fi
  if [[ "$st" =~ ^(pending|running|done)$ ]]; then [ "$st" = done ] && say "WARN $1 is done but its summary is missing (check its log)"; return; fi
  if [ $DRY = 1 ]; then say "DRY submit $1 (p$PRI) :: $2"; return; fi
  $PYQ scripts/local/gpu_queue.py submit --name "$1" --priority $PRI --need-mb 70000 --cmd "$2" >/dev/null && say "submitted $1 (p$PRI)"
}
rmv() { if [ $DRY = 1 ]; then say "DRY delete $*"; else rm -rf "$@" && say "deleted $*"; fi; }
while :; do
  left=0; tj=$(jobstate "$JOB")
  for s in $S4; do
    cleared $s && continue
    read -r N ACT <<< "$(act_of $s)"
    if [ -z "${N:-}" ]; then
      if [[ "$tj" =~ ^(failed|aborted|cancelled|done)$ ]]; then [ $DRY = 1 ] || say "drop step $s (train job $tj, no kept model)"; continue; fi
      left=$((left + 1)); continue
    fi
    if [ "$KIND" = pub ] && [ -z "${SEEN[$s]:-}" ] && [ $DRY = 0 ]; then SEEN[$s]=1; left=$((left + 1)); continue; fi   # one extra round: save complete
    FAILED=0; miss=0
    for t in $SETS; do
      [ -s $R/f4${VT}_${N}_$t/summary.json ] && continue; miss=$((miss + 1))
      PRI=$((PBASE - 2*(s/10))) sub ev4${VT}_${N}_$t "EVAL_K=4 PROMPT_VARIANT=$PV bash $L/a266_one_set_eval.sh $N $ACT $t"
    done
    if in_list $s "$S16"; then for t in $SETS; do
      [ -s $R/f${VT}_${N}_$t/summary.json ] && continue; miss=$((miss + 1))
      PRI=$((PBASE - 5 - 2*(s/10))) sub ev${VT}_${N}_$t "PROMPT_VARIANT=$PV bash $L/a266_one_set_eval.sh $N $ACT $t"
    done; fi
    if [ $miss -gt 0 ]; then [ $FAILED -ge $miss ] || left=$((left + 1)); continue; fi   # F1: a step whose only missing sets failed no longer holds the waiter
    # all summaries of s exist
    if in_list $s "$KEEP_FOREVER"; then   # F2: keep only the merged model
      merged_ok $N $s || { say "WARN step $s: all summaries exist but models/merged_${N}_step$s is incomplete - nothing removed"; continue; }
    fi
    if [ "$KIND" = rlbt ]; then
      if in_list $s "$KEEP_FOREVER"; then rmv $KP/$N/actor $KM/$N $KM/$N.lock; else rmv $KP/$N/actor $KM/$N $KM/$N.lock $D/models/merged_${N}_step$s; fi
    else lt=$(cat $D/checkpoints/pub/$LOC/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)
      if [ $s -lt $lt ]; then
        if in_list $s "$KEEP_FOREVER"; then rmv $D/checkpoints/pub/$LOC/global_step_$s $KM/$N $KM/$N.lock; else rmv $D/checkpoints/pub/$LOC/global_step_$s $KM/$N $KM/$N.lock $D/models/merged_${N}_step$s; fi
        [ $DRY = 1 ] || touch $D/checkpoints/pub/$LOC/.a266_cleared_$s
      else say "keep step $s (= resume step $lt)"; [[ "$tj" =~ ^(failed|aborted|cancelled|done)$ ]] || left=$((left + 1)); fi
    fi
  done
  [ $DRY = 1 ] && { say "DRY pass done (left=$left, train job state '${tj}')"; exit 0; }
  [ $left = 0 ] && { say "all steps handled"; exit 0; }
  sleep 300
done
