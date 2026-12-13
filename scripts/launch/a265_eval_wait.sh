#!/bin/bash
# a265 (12-12) D6: evaluation waiter for one 200-step arm. Start one per arm at submission; idempotent and resumable (state = files + queue only).
#   When a kept checkpoint of step s appears:
#     - every step in S4  : 5 sets (aime24 aime25 aime26 hmmt25 hmmt26) with 4 samples/problem -> eval/f4_<NAME>_<set>/  (a265_one_set_eval.sh, EVAL_K=4)
#     - steps in S16      : the same 5 sets with 16 samples -> eval/f_<NAME>_<set>/ (a232b_one_set_eval.sh, the normal layout)
#     - when all f4 summaries of s exist and s is not in KEEP_FOREVER (20 60 100 200): delete s's kept model, keep_hedge_m/<NAME> and models/merged_<NAME>_step<s>.
#   NAME = <VNAME>_s<seed>_step<s> (rlbt) or pub_<lineage>_step<s> (pub). Job names ev4_<NAME>_<set> / ev_<NAME>_<set>.
#   Never deletes what the trainer resumes from:
#     rlbt: only keep_hedge/<NAME>/actor is removed (a hard-linked copy; the lineage dir checkpoints/<lineage> is never touched) and keep_hedge/<NAME>/.kept stays,
#           so rlbt.sh's keeper skips that step after a restart instead of waiting for it forever.
#     pub : only checkpoints/pub/<lineage>/global_step_<s> with s < latest_checkpointed_iteration.txt (the resume step and anything newer are never removed).
# usage: a265_eval_wait.sh [--dry] JOB rlbt <VNAME>_s<seed>   |   a265_eval_wait.sh [--dry] JOB pub <lineage>
#   JOB = the training job name in the queue (tsv name); when it is failed/aborted/cancelled/done, steps that never appeared are dropped.
#   --dry: one pass, print what would be submitted/deleted, change nothing. EVAL_ROOT (default $D/eval) only for testing the logic.
#   start: setsid nohup bash scripts/launch/a265_eval_wait.sh rl_U_rlbt_s3_L200 rlbt U_rlbt_s3 >> /hdd_data/seungpil/scratch/logs/a265_wait_rl_U_rlbt_s3_L200.log 2>&1 < /dev/null &
set -uo pipefail
DRY=0; [ "${1:-}" = --dry ] && { DRY=1; shift; }
JOB=${1:?JOB}; KIND=${2:?rlbt|pub}; LOC=${3:?LOC}
D=/hdd_data/seungpil/scratch; KP=$D/checkpoints/keep_hedge; KM=$D/checkpoints/keep_hedge_m; R=${EVAL_ROOT:-$D/eval}
L=/home/ubuntu/seungpil/metacognition-math/scripts/launch; A=$D/analysis/u_checks_0925; PYQ=/hdd_data/seungpil/envs/simplerl/bin/python
S4=${S4:-"10 20 30 40 50 60 70 80 90 100 120 140 160 180 200"}; S16=${S16:-"20 60 100 200"}; KEEP_FOREVER=${KEEP_FOREVER:-"20 60 100 200"}
SETS="aime24 aime25 aime26 hmmt25 hmmt26"; PRI=${EVAL_PRI:-100}
cd /home/ubuntu/seungpil/metacognition-math
say() { echo "$(date +%m-%d_%H:%M) [a265 wait $LOC] $*"; }
jobstate() { python3 - "$1" <<'PYX'
import json,glob,sys
for st in ("running","pending","done","failed","aborted","cancelled"):
    for f in glob.glob(f"/hdd_data/seungpil/queue/{st}/*.json"):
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
cleared() {   # $1=step: the model of that step was already removed by this waiter
  if [ "$KIND" = rlbt ]; then [ -e $KP/${LOC}_step$1/.kept ] && [ ! -e $KP/${LOC}_step$1/actor ]
  else [ -e $D/checkpoints/pub/$LOC/.a265_cleared_$1 ]; fi
}
sub() {       # $1=jobname $2=cmd ; skips when the job exists in pending/running/done
  local st; st=$(jobstate "$1")
  if [[ "$st" =~ ^(pending|running|done)$ ]]; then [ "$st" = done ] && say "WARN $1 is done but its summary is missing (check its log)"; return; fi
  if [ $DRY = 1 ]; then say "DRY submit $1 :: $2"; return; fi
  $PYQ scripts/local/gpu_queue.py submit --name "$1" --priority $PRI --need-mb 70000 --cmd "$2" >/dev/null && say "submitted $1 (p$PRI)"
}
rmv() { if [ $DRY = 1 ]; then say "DRY delete $*"; else rm -rf "$@" && say "deleted $*"; fi; }
declare -A SEEN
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
    miss4=0
    for t in $SETS; do
      [ -s $R/f4_${N}_$t/summary.json ] && continue; miss4=$((miss4 + 1))
      sub ev4_${N}_$t "EVAL_K=4 PROMPT_VARIANT=plain bash $L/a265_one_set_eval.sh $N $ACT $t"
    done
    if in_list $s "$S16"; then for t in $SETS; do
      [ -s $R/f_${N}_$t/summary.json ] || sub ev_${N}_$t "PROMPT_VARIANT=plain bash $A/a232b_one_set_eval.sh $N $ACT $t"
    done; fi
    ok16=1; if in_list $s "$S16"; then for t in $SETS; do [ -s $R/f_${N}_$t/summary.json ] || ok16=0; done; fi
    if [ $miss4 -gt 0 ] || [ $ok16 = 0 ]; then left=$((left + 1)); continue; fi
    in_list $s "$KEEP_FOREVER" && continue
    # all summaries of s exist and s is not kept forever -> remove the model copies of s
    if [ "$KIND" = rlbt ]; then rmv $KP/$N/actor $KM/$N $KM/$N.lock $D/models/merged_${N}_step$s
    else lt=$(cat $D/checkpoints/pub/$LOC/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)
      if [ $s -lt $lt ]; then rmv $D/checkpoints/pub/$LOC/global_step_$s $KM/$N $KM/$N.lock $D/models/merged_${N}_step$s; [ $DRY = 1 ] || touch $D/checkpoints/pub/$LOC/.a265_cleared_$s
      else say "keep step $s (= resume step $lt)"; [[ "$tj" =~ ^(failed|aborted|cancelled|done)$ ]] || left=$((left + 1)); fi
    fi
  done
  [ $DRY = 1 ] && { say "DRY pass done (left=$left, train job state '${tj}')"; exit 0; }
  [ $left = 0 ] && { say "all steps handled"; exit 0; }
  sleep 300
done
