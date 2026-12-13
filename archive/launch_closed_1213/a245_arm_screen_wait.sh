#!/bin/bash
# a245 (12-05): when a stage-1 arm's step-20 checkpoint is kept, submit its AIME screen (aime24, aime25, aime26; k=16) once.
# Baseline (rl_TdecayB0r step 20) on these three sets: s3 .659, s5 .667, s7 .666. Full 5 sets + hdev only for arms at or above it.
K=/hdd_data/seungpil/scratch/checkpoints/keep_hedge; R=/home/ubuntu/seungpil/metacognition-math; M=/hdd_data/seungpil/scratch/logs/a245_seen; mkdir -p $M
while true; do
  for d in $K/S1*_step20; do n=$(basename $d); [ -f $d/.kept ] && [ ! -f $M/$n ] || continue
    for s in aime24 aime25 aime26; do /hdd_data/seungpil/envs/simplerl/bin/python $R/scripts/local/gpu_queue.py submit --name ev_${n}_$s --priority 125 --need-mb 70000 --cmd "bash $R/scripts/exp/eval.sh $n $d/actor $s" | tail -1; done; touch $M/$n; done
  [ $(ls $M | wc -l) -ge 6 ] && break; sleep 300
done
