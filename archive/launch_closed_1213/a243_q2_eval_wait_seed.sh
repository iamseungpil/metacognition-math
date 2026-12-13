#!/bin/bash
# a243 (12-04): a233_q2_eval_wait.sh with the seed as an argument (a233 hardcodes _s3_). Same logic: when a pub checkpoint of the arm is saved,
# submit 6 one-set eval jobs (a232b) at priority 120. Steps are LOCAL (step 10 = global step 30 of B0).
# usage: setsid nohup bash a243_q2_eval_wait_seed.sh VNAME SEED pub:<lineage> ["10 20 40"] >> /hdd_data/seungpil/scratch/logs/a243_q2_eval_wait.log 2>&1 &
#   e.g. a243_q2_eval_wait_seed.sh Q2C_grpo20k 5 pub:q2c_grpo_s5   -> ev_Q2C_grpo20k_s5_step{10,20,40}_<set>
VN=${1:?VNAME}; SEED=${2:?SEED}; KIND=${3:?pub:lineage}; STEPS=${4:-"10 20 40"}
D=/hdd_data/seungpil/scratch; A=$D/analysis/u_checks_0925; PYQ=/hdd_data/seungpil/envs/simplerl/bin/python
cd /home/ubuntu/seungpil/metacognition-math
L=$D/checkpoints/pub/${KIND#pub:}
for s in $STEPS; do
  N=${VN}_s${SEED}_step$s; ACT=$L/global_step_$s/actor
  until [ "$(cat $L/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)" -ge $s ] && [ -f $ACT/model_world_size_1_rank_0.pt ]; do sleep 300; done; sleep 120
  for t in aime24 aime25 hmmt25 aime26 hmmt26 hdev; do
    grep -lq "\"ev_${N}_$t\"" /hdd_data/seungpil/queue/{pending,running,done}/*.json 2>/dev/null && continue
    $PYQ scripts/local/gpu_queue.py submit --name ev_${N}_$t --priority 120 --need-mb 70000 --cmd "bash $A/a232b_one_set_eval.sh $N $ACT $t" >/dev/null \
      && echo "$(date +%m-%d_%H:%M) submitted ev_${N}_$t"
  done
done
echo "$(date +%m-%d_%H:%M) a243 $VN s$SEED all steps submitted"
