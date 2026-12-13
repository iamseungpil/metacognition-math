#!/bin/bash
# a251 (12-06): first-attempt arms at cap 20k (S1y*): when keep_hedge/S1y*_step{20,40} is kept, submit its 5 test sets + hdev once
# (baseline rl_TdecayB0W20_s3 5-set: step 20 .531, 40 .503, 60 .489). Exits after 120 h. Seen markers: logs/a251_seen.
K=/hdd_data/seungpil/scratch/checkpoints/keep_hedge; R=/home/ubuntu/seungpil/metacognition-math; M=/hdd_data/seungpil/scratch/logs/a251_seen; mkdir -p $M
END=$(( $(date +%s) + 120 * 3600 ))
while [ "$(date +%s)" -lt "$END" ]; do
  for d in $K/S1y*_step20 $K/S1y*_step40; do n=$(basename $d); [ -f $d/.kept ] && [ ! -f $M/$n ] || continue
    for s in aime24 aime25 aime26 hmmt25 hmmt26 hdev; do /hdd_data/seungpil/envs/simplerl/bin/python $R/scripts/local/gpu_queue.py submit --name ev_${n}_$s --priority 123 --need-mb 70000 --cmd "bash $R/scripts/exp/eval.sh $n $d/actor $s" | tail -1; done; touch $M/$n; done
  sleep 300
done
