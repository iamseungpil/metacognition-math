#!/bin/bash
# a130_watch2 (10-30): a130_watch.sh 와 같고, 평가 스텝(STEPS, 기본 "20 40 60 100")과 우선순위(PRIO, 기본 100 = B 평가 101 다음)를 고를 수 있음. 사용: STEPS="20 100" PRIO=100 bash a130_watch2.sh ARM SEED
cd /home/ubuntu/seungpil/metacognition-math
arm=${1:?ARM}; sd=${2:?SEED}; D=/hdd_data/seungpil/scratch; C=$D/checkpoints/pub/${arm}_s${sd}; A=$D/analysis/u_checks_0925; Q=/hdd_data/seungpil/envs/simplerl/bin/python
for s in ${STEPS:-20 40 60 100}; do
  n=pub_${arm}_s${sd}_step$s
  until [ "$(cat $C/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)" -ge $s ] && [ -s $C/global_step_$s/actor/model_world_size_1_rank_0.pt ]; do sleep 120; done
  [ -e $D/eval/f_${n}_aime24 ] && { echo "$(date +%m-%d_%H:%M) skip $n (eval dir exists)"; continue; }
  $Q scripts/local/gpu_queue.py submit --name f_$n --priority ${PRIO:-100} --need-mb 70000 --cmd "bash $A/a117_full_eval.sh $n $C/global_step_$s/actor" && echo "$(date +%m-%d_%H:%M) submitted f_$n"
done
