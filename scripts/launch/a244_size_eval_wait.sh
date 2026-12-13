#!/bin/bash
# a244 (12-04): eval waiter for the thinking-mode 1.7B / 8B runs. When a kept checkpoint appears, submit the SAME eval as 4B, one job per set
#   (a232b_one_set_eval.sh: aime24 aime25 hmmt25 aime26 hmmt26 k=16, hdev k=4; T .7 top-p .8 top-k 20, 38,912 tokens, seed 11) with MC_THINK=1
#   (= how f_q17k_base_* / f_q8k_base_* were made: a176_base_eval.sh exports MC_THINK=1 and calls the same a79_gen_multi.py with the same sampler).
#   Job names ev_<NAME>_<set>, NAME = pub_<lineage>_step<s> (public arms) or <keep name> (our stack), outputs eval/f_<NAME>_<set>/.
#   Targets (one argument each):  pub:<lineage under checkpoints/pub>:<steps comma list>   |   keep:<keep dir>:<name prefix>:<steps comma list>
#   Default targets = the 1.7B thinking GRPO / RLRT controls (steps 20,40,60,100). A target whose training job is failed/aborted/cancelled is dropped.
#   Never deletes anything. Idempotent: a set whose job exists in pending/running/done, or whose texts.jsonl exists, is skipped.
# usage: setsid nohup bash scripts/launch/a244_size_eval_wait.sh [targets...] >> /hdd_data/seungpil/scratch/logs/a244_size_eval_wait.log 2>&1 < /dev/null &
set -uo pipefail
D=/hdd_data/seungpil/scratch; A=$D/analysis/u_checks_0925; Q=/hdd_data/seungpil/queue; PYQ=/hdd_data/seungpil/envs/simplerl/bin/python
PRI=${EVAL_PRI:-76}; SETS="aime24 aime25 hmmt25 aime26 hmmt26 hdev"
cd /home/ubuntu/seungpil/metacognition-math
[ $# -gt 0 ] || set -- pub:pm893_q17k_r20kw_grpo_s3:20,40,60,100 pub:pm893_q17k_r20kw_rlrt_s3:20,40,60,100
say() { echo "$(date +%m-%d_%H:%M) [a244 eval] $*"; }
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
submit() {  # NAME ACTOR_DIR
  local t
  for t in $SETS; do
    [ -s $D/eval/f_${1}_$t/texts.jsonl ] && continue
    [[ "$(jobstate ev_${1}_$t)" =~ ^(pending|running|done)$ ]] && continue
    $PYQ scripts/local/gpu_queue.py submit --name ev_${1}_$t --priority $PRI --need-mb 70000 \
      --cmd "MC_THINK=1 PROMPT_VARIANT=plain bash $A/a232b_one_set_eval.sh $1 $2 $t" >/dev/null && say "submitted ev_${1}_$t (p$PRI)"
  done
}
declare -A DONE SEEN
while :; do
  left=0
  for T in "$@"; do
    IFS=: read -r kind a b c <<< "$T"
    if [ "$kind" = pub ]; then L=$D/checkpoints/pub/$a; steps=$b; tj=$a; else K=$a; pre=$b; steps=$c; tj=${pre}; fi
    for s in ${steps//,/ }; do
      key="$T@$s"; [ -n "${DONE[$key]:-}" ] && continue
      if [ "$kind" = pub ]; then
        N=pub_${a}_step$s; ACT=$L/global_step_$s/actor
        if [ "$(cat $L/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)" -ge $s ] && ls $ACT/model_world_size_*_rank_0.pt >/dev/null 2>&1 && [ -d $ACT/huggingface ]; then
          [ -n "${SEEN[$key]:-}" ] || { SEEN[$key]=1; left=$((left + 1)); continue; }   # one extra round (5 min) so the save is complete
          submit $N $ACT; DONE[$key]=1; continue
        fi
      else
        N=${pre}_step$s; ACT=$K/$N/actor
        if [ -e $K/$N/.kept ]; then submit $N $ACT; DONE[$key]=1; continue; fi
      fi
      # training job ended (failed/aborted/cancelled, or done without this step) -> drop
      st=$(for j in "rl_$tj" "$tj" "${tj%_step*}"; do x=$(jobstate $j); [ -n "$x" ] && { echo $x; break; }; done)
      if [[ "$st" =~ ^(failed|aborted|cancelled|done)$ ]]; then say "drop $key (train job $st)"; DONE[$key]=1; continue; fi
      left=$((left + 1))
    done
  done
  [ $left = 0 ] && { say "all targets handled"; exit 0; }
  sleep 300
done
