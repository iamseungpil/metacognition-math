#!/usr/bin/env bash
# a78i (10-27): keep_hedge/TdecayX_s<SEED>_step20/.kept 가 생기면 전체 평가(a117_full_eval.sh, 우선순위 101) f_TdecayX_s<SEED>_step20 을 한 번 제출하고 종료. 인자: 시드(기본 5)
cd /home/ubuntu/seungpil/metacognition-math
S=${1:-5}; K=/hdd_data/seungpil/scratch/checkpoints/keep_hedge; A=/hdd_data/seungpil/scratch/analysis/u_checks_0925; Q=/hdd_data/seungpil/envs/simplerl/bin/python
n=TdecayX_s${S}_step20
until [ -e $K/$n/.kept ]; do sleep 120; done
$Q scripts/local/gpu_queue.py submit --name f_$n --priority 101 --need-mb 70000 --cmd "bash $A/a117_full_eval.sh $n $K/$n/actor" && echo "$(date +%m-%d_%H:%M) submitted f_$n"
