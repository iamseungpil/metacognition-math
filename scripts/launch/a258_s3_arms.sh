#!/bin/bash
# a258 stage 3 (12-09): Qwen3-4B-Base arms + their evals. CPU waiter (started by a258_s2_data.sh after its gate; never edit after start).
#   1 submits the tsv rows (scripts/exp/train.sh NAME --submit; priority = tsv prio): rl_B4base_rlbt_s3_L20 132 · rl_B4base_gate_s3_L20 132 ·
#     rl_B4base_ctrl_s3_L20 131 · rl_pub_B4base_grpo_s3 130 · rl_pub_B4base_rlrt_s3 130. A row whose job already exists is skipped.
#   2 for every kept model (keep_hedge/<VNAME>_s3_step{10,20}; pub/B4base_r20kw_<arm>_s3/global_step_{20,40,60,100}) submits the 5-set eval
#     ev_<NAME>_<set> (a258_eval_one.sh, prio 131; sets aime24 aime25 aime26 hmmt25 hmmt26). A target whose training job ended without the step is dropped.
# usage: setsid nohup bash scripts/launch/a258_s3_arms.sh >> /hdd_data/seungpil/scratch/logs/a258_s3.log 2>&1 < /dev/null &
set -uo pipefail
D=/hdd_data/seungpil/scratch; L=/home/ubuntu/seungpil/metacognition-math/scripts/launch; J=$D/logs/a258_journal.md
PYQ=/hdd_data/seungpil/envs/simplerl/bin/python; SETS="aime24 aime25 aime26 hmmt25 hmmt26"
cd /home/ubuntu/seungpil/metacognition-math
log() { echo "- $(date +%m-%d\ %H:%M) [a258 s3] $*" | tee -a $J; }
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
[ -s $D/data/mc_pfx_base4b_1209.parquet ] || { log "STOP: no data"; exit 1; }
for n in rl_B4base_rlbt_s3_L20 rl_B4base_gate_s3_L20 rl_B4base_ctrl_s3_L20 rl_pub_B4base_grpo_s3 rl_pub_B4base_rlrt_s3; do
  [ -n "$(jobstate $n)" ] && { log "$n already queued ($(jobstate $n))"; continue; }
  scripts/exp/train.sh $n --submit > /dev/null 2>&1 && log "submitted $n" || log "submit FAILED $n"; sleep 2
done
submit() {  # NAME ACTOR_DIR
  local t; for t in $SETS; do
    [ -s $D/eval/f_${1}_$t/texts.jsonl ] && continue; [[ "$(jobstate ev_${1}_$t)" =~ ^(pending|running|done)$ ]] && continue
    $PYQ scripts/local/gpu_queue.py submit --name ev_${1}_$t --priority 131 --need-mb 70000 --cmd "bash $L/a258_eval_one.sh $1 $2 $t" > /dev/null && log "submitted ev_${1}_$t (p131)"
  done; }
K=$D/checkpoints/keep_hedge; PB=$D/checkpoints/pub
T="keep:B4base:rl_B4base_rlbt_s3_L20:10,20 keep:B4basegate:rl_B4base_gate_s3_L20:10,20 keep:B4basectrl:rl_B4base_ctrl_s3_L20:10,20
   pub:B4base_r20kw_grpo_s3:rl_pub_B4base_grpo_s3:20,40,60,100 pub:B4base_r20kw_rlrt_s3:rl_pub_B4base_rlrt_s3:20,40,60,100"
declare -A DONE SEEN
while :; do
  left=0
  for t in $T; do IFS=: read -r kind a job steps <<< "$t"
    for s in ${steps//,/ }; do key="$a@$s"; [ -n "${DONE[$key]:-}" ] && continue
      if [ $kind = keep ]; then N=${a}_s3_step$s; ACT=$K/$N/actor; [ -e $K/$N/.kept ] && { submit $N $ACT; DONE[$key]=1; continue; }
      else N=pub_${a}_step$s; ACT=$PB/$a/global_step_$s/actor
        if [ "$(cat $PB/$a/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)" -ge $s ] && ls $ACT/model_world_size_*_rank_0.pt > /dev/null 2>&1 && [ -d $ACT/huggingface ]; then
          [ -n "${SEEN[$key]:-}" ] || { SEEN[$key]=1; left=$((left + 1)); continue; }   # one more round so the save is complete
          submit $N $ACT; DONE[$key]=1; continue; fi
      fi
      st=$(jobstate $job); [[ "$st" =~ ^(failed|aborted|cancelled|done)$ ]] && { log "drop $key (train job $job $st)"; DONE[$key]=1; continue; }
      left=$((left + 1))
    done
  done
  [ $left = 0 ] && { log "all evals submitted; stage 3 waiter ends"; exit 0; }
  sleep 300
done
