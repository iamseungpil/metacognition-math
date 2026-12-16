#!/bin/bash
# a220 (11-16): submit validation + test evals for each kept step of one RLBT run. usage: a220_eval_wait.sh VNAME
V=$1; S=/hdd_data/seungpil/scratch/analysis/u_checks_0925; KP=/hdd_data/seungpil/scratch/checkpoints/keep_hedge; cd /home/ubuntu/seungpil/metacognition-math
for s in 10 20 40 60 80 100; do N=${V}_s3_step$s
  until [ -e $KP/$N/.kept ]; do sleep 300; done
  for p in sel:a157_sel_eval.sh f:a117_full_eval.sh; do
    python scripts/local/gpu_queue.py submit --name ${p%%:*}_$N --priority 102 --need-mb 70000 --cmd "bash $S/${p##*:} $N $KP/$N/actor" | tail -1
  done; echo "$(date +%m-%d\ %H:%M) submitted $N"
done
