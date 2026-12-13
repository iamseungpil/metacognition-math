#!/bin/bash
# a254 (12-06): first-attempt arms on the 7k lineage (S1z*): when keep_hedge/S1z*_step20 is kept, submit 5 test sets + hdev once (baseline rl_TdecayB0r 5-set .548/.555/.547).
K=/hdd_data/seungpil/scratch/checkpoints/keep_hedge; R=/home/ubuntu/seungpil/metacognition-math; M=/hdd_data/seungpil/scratch/logs/a254_seen; mkdir -p $M
END=$(( $(date +%s) + 120 * 3600 ))
while [ "$(date +%s)" -lt "$END" ]; do
  for d in $K/S1z*_step20; do n=$(basename $d); [ -f $d/.kept ] && [ ! -f $M/$n ] || continue
    for s in aime24 aime25 aime26 hmmt25 hmmt26 hdev; do /hdd_data/seungpil/envs/simplerl/bin/python $R/scripts/local/gpu_queue.py submit --name ev_${n}_$s --priority 123 --need-mb 70000 --cmd "bash $R/scripts/exp/eval.sh $n $d/actor $s" | tail -1; done; touch $M/$n; done
  sleep 300
done
