#!/bin/bash
# a255 (12-06): peak arms on the 7k lineage (S1z*, S1k100, S1cap5): when keep_hedge/<ARM>_s3_step20 is kept, submit its AIME screen
# (aime24 aime25 aime26) once at p125. Baseline rl_TdecayB0r s3 on these three: .659. hmmt25/hmmt26 (5-set) only for arms at or above it.
K=/hdd_data/seungpil/scratch/checkpoints/keep_hedge; R=/home/ubuntu/seungpil/metacognition-math; M=/hdd_data/seungpil/scratch/logs/a255_seen; mkdir -p $M
END=$(( $(date +%s) + 96 * 3600 ))
while [ "$(date +%s)" -lt "$END" ]; do
  for d in $K/S1z*_step20 $K/S1k100_s3_step20 $K/S1cap5_s3_step20; do n=$(basename $d); [ -f $d/.kept ] && [ ! -f $M/$n ] || continue
    for s in aime24 aime25 aime26; do /hdd_data/seungpil/envs/simplerl/bin/python $R/scripts/local/gpu_queue.py submit --name ev_${n}_$s --priority 125 --need-mb 70000 --cmd "bash $R/scripts/exp/eval.sh $n $d/actor $s" | tail -1; done; touch $M/$n; done
  sleep 300
done
