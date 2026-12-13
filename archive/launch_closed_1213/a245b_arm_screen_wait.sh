#!/bin/bash
# a245b (12-05): a245 logic for the S1x loss arms (a246_arm.sh): when keep_hedge/S1x*_step20 is kept, submit its AIME screen
# (aime24, aime25, aime26; k=16) once. No arm limit; exits after 72 h. Seen markers: logs/a245b_seen.
# Baseline (rl_TdecayB0r step 20) on these three sets: s3 .659, s5 .667, s7 .666. Full 5 sets + hdev only for arms at or above it.
K=/hdd_data/seungpil/scratch/checkpoints/keep_hedge; R=/home/ubuntu/seungpil/metacognition-math; M=/hdd_data/seungpil/scratch/logs/a245b_seen; mkdir -p $M
END=$(( $(date +%s) + 72 * 3600 ))
while [ "$(date +%s)" -lt "$END" ]; do
  for d in $K/S1x*_step20; do n=$(basename $d); [ -f $d/.kept ] && [ ! -f $M/$n ] || continue
    for s in aime24 aime25 aime26; do /hdd_data/seungpil/envs/simplerl/bin/python $R/scripts/local/gpu_queue.py submit --name ev_${n}_$s --priority 125 --need-mb 70000 --cmd "bash $R/scripts/exp/eval.sh $n $d/actor $s" | tail -1; done; touch $M/$n; done
  sleep 300
done
echo "[a245b] 72 h passed, exit ($(ls $M | wc -l) arms submitted)"
