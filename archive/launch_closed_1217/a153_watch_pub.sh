#!/bin/bash
# a153 (10-31): public-baseline eval watcher (a141_watch_pub.sh with a153_eval.sh).  usage: LPFX=pm893_q17_ [NR=1] [STEPS="20 40 60 100"] bash a153_watch_pub.sh ARM SEED
#   a step is ready when latest_checkpointed_iteration >= N and the last rank's model shard exists. Eval names pub_<LPFX><arm>_s<seed>_step<N>.
cd /home/ubuntu/seungpil/metacognition-math
arm=${1:?ARM}; sd=${2:?SEED}; L=${LPFX:?LPFX}; NR=${NR:-1}; D=/hdd_data/seungpil/scratch; C=$D/checkpoints/pub/${L}${arm}_s${sd}; A=$D/analysis/u_checks_0925; Q=/hdd_data/seungpil/envs/simplerl/bin/python
for s in ${STEPS:-20 40 60 100}; do
  n=pub_${L}${arm}_s${sd}_step$s
  until [ "$(cat $C/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)" -ge $s ] && [ -s $C/global_step_$s/actor/model_world_size_${NR}_rank_$((NR - 1)).pt ]; do sleep 120; done
  [ -e $D/eval/f_${n}_aime24 ] && { echo "$(date +%m-%d_%H:%M) skip $n (eval dir exists)"; continue; }
  W=0; [ "$s" -lt 100 ] || W=1
  $Q scripts/local/gpu_queue.py submit --name f_$n --priority ${PRIO_F:-100} --need-mb 70000 --cmd "bash $A/a153_eval.sh $n $C/global_step_$s/actor $W $C" && echo "$(date +%m-%d_%H:%M) submitted f_$n (wide=$W)"
done
