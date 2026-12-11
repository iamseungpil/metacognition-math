#!/bin/bash
# a171 (11-05): hdev/2026 selection evals (a157) for the 1.7B public arms whose watcher (a153_watch_pub.sh) submits only contest evals.
#   waits for the merged copy that a153_eval.sh keeps (models/merged_pub_pm893_q17_<arm>_s3_step<N>_step<N>), then submits sel_ (priority 99).
# usage: setsid nohup bash a171_selwatch.sh rlsd_paper sdpo_ema >> logs/a171_selwatch.log 2>&1 &
cd /home/ubuntu/seungpil/metacognition-math; D=/hdd_data/seungpil/scratch; A=$D/analysis/u_checks_0925; Q=/hdd_data/seungpil/envs/simplerl/bin/python
one() { local n=pub_pm893_q17_${1}_s3_step$2 m=$D/models/merged_pub_pm893_q17_${1}_s3_step${2}_step$2
  until [ -f $m/config.json ] && ls $m/*safetensors* >/dev/null 2>&1 && [ -s $D/eval/f_${n}_hmmt25/summary.json ]; do sleep 300; done
  grep -l "\"sel_$n\"" /hdd_data/seungpil/queue/*/*.json >/dev/null 2>&1 && return
  $Q scripts/local/gpu_queue.py submit --name sel_$n --priority 99 --need-mb 70000 --cmd "bash $A/a157_sel_eval.sh $n $m" >/dev/null && echo "$(date +%m-%d_%H:%M) submitted sel_$n"; }
for arm in "$@"; do for s in 20 40 60 100; do one $arm $s & done; done; wait
