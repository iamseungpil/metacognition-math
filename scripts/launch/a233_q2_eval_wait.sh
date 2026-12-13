#!/bin/bash
# a233 (12-01): question-2 arms (continue from B0r step 20). When a checkpoint of an arm is saved, submit 6 eval jobs (one test set each,
# a232b) at priority 120 (evals before training, p110). Steps are LOCAL (step 10 = global step 30 of B0).
# usage: setsid nohup bash a233_q2_eval_wait.sh VNAME KIND "steps" >> logs/a233_q2_eval_wait.log 2>&1 &
#   KIND=keep  -> a225 keeper copy  $D/checkpoints/keep_hedge/<VNAME>_s3_step<N>/actor (+ .kept)
#   KIND=pub:<lineage> -> a176 run   $D/checkpoints/pub/<lineage>/global_step_<N>/actor (latest_checkpointed_iteration >= N)
VN=${1:?VNAME}; KIND=${2:?KIND}; STEPS=${3:-"10 20 40"}
D=/hdd_data/seungpil/scratch; A=$D/analysis/u_checks_0925; PYQ=/hdd_data/seungpil/envs/simplerl/bin/python
cd /home/ubuntu/seungpil/metacognition-math
for s in $STEPS; do
  N=${VN}_s3_step$s
  if [ "$KIND" = keep ]; then ACT=$D/checkpoints/keep_hedge/$N/actor; until [ -e $D/checkpoints/keep_hedge/$N/.kept ]; do sleep 300; done
  else L=$D/checkpoints/pub/${KIND#pub:}; ACT=$L/global_step_$s/actor
    until [ "$(cat $L/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)" -ge $s ] && [ -f $ACT/model_world_size_1_rank_0.pt ]; do sleep 300; done; sleep 120; fi
  for t in aime24 aime25 hmmt25 aime26 hmmt26 hdev; do
    grep -lq "\"ev_${N}_$t\"" /hdd_data/seungpil/queue/{pending,running,done}/*.json 2>/dev/null && continue
    $PYQ scripts/local/gpu_queue.py submit --name ev_${N}_$t --priority 120 --need-mb 70000 --cmd "bash $A/a232b_one_set_eval.sh $N $ACT $t" >/dev/null \
      && echo "$(date +%m-%d_%H:%M) submitted ev_${N}_$t"
  done
done
echo "$(date +%m-%d_%H:%M) a233 $VN all steps submitted"
