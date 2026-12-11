#!/bin/bash
# a130 (10-29): 공개 베이스라인 <ARM>_s<SEED> 의 보관 스텝 20·40·60·100 이 완전히 저장되면(latest_checkpointed_iteration.txt >= N: verl 이 저장을 다 마친 뒤 쓴다) 전체 평가(a117, 우선순위 101)를 스텝마다 한 번 제출. 사용: bash a130_watch.sh ARM SEED
cd /home/ubuntu/seungpil/metacognition-math
arm=${1:?ARM}; sd=${2:?SEED}; D=/hdd_data/seungpil/scratch; C=$D/checkpoints/pub/${arm}_s${sd}; A=$D/analysis/u_checks_0925; Q=/hdd_data/seungpil/envs/simplerl/bin/python
for s in 20 40 60 100; do
  n=pub_${arm}_s${sd}_step$s
  until [ "$(cat $C/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)" -ge $s ] && [ -s $C/global_step_$s/actor/model_world_size_1_rank_0.pt ]; do sleep 120; done
  [ -e $D/eval/f_${n}_aime24 ] && { echo "$(date +%m-%d_%H:%M) skip $n (eval dir exists)"; continue; }
  $Q scripts/local/gpu_queue.py submit --name f_$n --priority 101 --need-mb 70000 --cmd "bash $A/a117_full_eval.sh $n $C/global_step_$s/actor" && echo "$(date +%m-%d_%H:%M) submitted f_$n"
done
