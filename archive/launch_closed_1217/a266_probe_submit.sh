#!/bin/bash
# a266 (12-12): prints the four queue commands of the prerequisite probe (does not submit). Then, on CPU when all four logs end in "DONE":
#   /hdd_data/seungpil/envs/verl09/bin/python /home/ubuntu/seungpil/metacognition-math/scripts/launch/a266_probe.py verdict
set -euo pipefail
for A in A B C D; do
  echo "/hdd_data/seungpil/envs/simplerl/bin/python scripts/local/gpu_queue.py submit --name pr_a266_probe_$A --priority 140 --need-mb 70000 --cmd \"bash /home/ubuntu/seungpil/metacognition-math/scripts/launch/a266_probe.sh $A\""
done
