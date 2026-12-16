#!/bin/bash
# a220b (11-21): = a220 with seed and step list. usage: a220b_eval_wait.sh VNAME SEED "10 20 40"
V=$1; SD=$2; STEPS=${3:-"10 20 40"}; S=/hdd_data/seungpil/scratch/analysis/u_checks_0925; KP=/hdd_data/seungpil/scratch/checkpoints/keep_hedge; cd /home/ubuntu/seungpil/metacognition-math
for s in $STEPS; do N=${V}_s${SD}_step$s
  until [ -e $KP/$N/.kept ]; do sleep 300; done
  for p in sel:a157_sel_eval.sh f:a117_full_eval.sh; do
    python scripts/local/gpu_queue.py submit --name ${p%%:*}_$N --priority 102 --need-mb 70000 --cmd "bash $S/${p##*:} $N $KP/$N/actor" | tail -1
  done; echo "$(date +%m-%d\ %H:%M) submitted $N"
done
