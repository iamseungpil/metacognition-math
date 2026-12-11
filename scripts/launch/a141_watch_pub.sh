#!/bin/bash
# a141 (10-31): public-baseline eval watcher with lineage prefix and rank count (a130_watch2.sh generalised).
#   usage: LPFX=q17_ [NR=1] [EVAL=q8] [STEPS="20 40 60 100"] [PRIO_F=100] [PRIO_X=99] bash a141_watch_pub.sh ARM SEED
#   a step is ready when latest_checkpointed_iteration >= N and the last rank's model shard exists. Eval names pub_<LPFX><arm>_s<seed>_step<N> (contain q17/q8).
#   at step 100 also the wide eval (a120): separate job for q17, inside the wrapper for q8.
cd /home/ubuntu/seungpil/metacognition-math
arm=${1:?ARM}; sd=${2:?SEED}; L=${LPFX:-}; NR=${NR:-1}; D=/hdd_data/seungpil/scratch; C=$D/checkpoints/pub/${L}${arm}_s${sd}; A=$D/analysis/u_checks_0925; Q=/hdd_data/seungpil/envs/simplerl/bin/python
for s in ${STEPS:-20 40 60 100}; do
  n=pub_${L}${arm}_s${sd}_step$s
  until [ "$(cat $C/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)" -ge $s ] && [ -s $C/global_step_$s/actor/model_world_size_${NR}_rank_$((NR - 1)).pt ]; do sleep 120; done
  [ -e $D/eval/f_${n}_aime24 ] && { echo "$(date +%m-%d_%H:%M) skip $n (eval dir exists)"; continue; }
  if [ "${EVAL:-}" = q8 ]; then
    W=0; [ "$s" -lt 100 ] || W=1
    $Q scripts/local/gpu_queue.py submit --name f_$n --priority ${PRIO_F:-100} --need-mb 70000 --cmd "bash $A/a141_eval_q8.sh $n $C/global_step_$s/actor $W $C" && echo "$(date +%m-%d_%H:%M) submitted f_$n (wide=$W)"
  else
    $Q scripts/local/gpu_queue.py submit --name f_$n --priority ${PRIO_F:-100} --need-mb 70000 --cmd "bash $A/a117_full_eval.sh $n $C/global_step_$s/actor" && echo "$(date +%m-%d_%H:%M) submitted f_$n"
    [ "$s" -lt 100 ] || $Q scripts/local/gpu_queue.py submit --name x_$n --priority ${PRIO_X:-99} --need-mb 70000 --cmd "bash $A/a120_ext_eval.sh $n $C/global_step_$s/actor" && echo "$(date +%m-%d_%H:%M) submitted x_$n"
  fi
done
