#!/bin/bash
# a265 (12-12): queue commands for the data of the 200-step uniform arms. Prints them; --submit puts them in the queue (the lead decides).
#   1) a265_gen.py: 4 base solutions for the 7,513 problems of std3200/pool_rest_q4.parquet (= clean list minus gen_q4), NS shards (default 8).
#      Measured on gen_q4: 800 problems ~52 min per GPU job -> ~940 problems ~1 h per shard with 8 shards.
#   2) after all gen shards log "[a265-gen] done": CPU  a265_pfx.py --texts_only  then NB box-scoring parts (a265_box.sh, ~7 GPU-h in total).
#   3) after all parts have DONE: CPU  a265_pfx.py --cut commit --box_scores ...  then  a265_pub_data.py  (see the printed lines).
# usage: bash a265_submit_data.sh [gen|box] [--submit]     (NS=8 NB=4 PRI=100 env)
set -uo pipefail
WHAT=${1:-gen}; SUB=${2:-}; NS=${NS:-8}; NB=${NB:-4}; PRI=${PRI:-100}
R=/home/ubuntu/seungpil/metacognition-math; L=$R/scripts/launch; S=/hdd_data/seungpil/scratch/data/std3200
W=/hdd_data/seungpil/scratch/data/mc_pfx_dapoall_u1_work; PY=/hdd_data/seungpil/envs/verl09/bin/python; PYQ=/hdd_data/seungpil/envs/simplerl/bin/python
ENV="PROMPT_VARIANT=plain HF_HOME=/hdd_data/seungpil/scratch/hf_home HF_DATASETS_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 MC_EAGER=0 TMPDIR=/hdd_data/seungpil/tmp"
q() {   # NAME NEED_MB CMD
  echo "$PYQ $R/scripts/local/gpu_queue.py submit --name $1 --priority $PRI --need-mb $2 --cmd \"$3\""
  [ "$SUB" = --submit ] && $PYQ $R/scripts/local/gpu_queue.py submit --name "$1" --priority $PRI --need-mb "$2" --cmd "$3"
}
mkdir -p $S/logs
case $WHAT in
  gen) for i in $(seq 0 $((NS - 1))); do
         q a265_gen_q4rest_s$i 50000 "cd $R && $ENV $PY $L/a265_gen.py --model /hdd_data/seungpil/scratch/models/Qwen3-4B-Instruct-2507 --pool pool_rest_q4.parquet --out_dir gen_q4_rest --shard $i --nshard $NS >> $S/logs/gen_q4rest_s$i.log 2>&1"
       done ;;
  box) echo "# first (CPU): cd $R && CUDA_VISIBLE_DEVICES= $PY $L/a265_pfx.py --texts_only"
       for i in $(seq 0 $((NB - 1))); do q a265_box_u1_p$i 70000 "bash $L/a265_box.sh $W $i $NB >> $W/box_p$i.log 2>&1"; done
       echo "# then (CPU): cd $R && CUDA_VISIBLE_DEVICES= $PY $L/a265_pfx.py --cut commit --box_scores $W/box_*of$NB/box_scores.jsonl"
       echo "# then (CPU): cd $R && CUDA_VISIBLE_DEVICES= $PY $L/a265_pub_data.py   # -> pub_train_dapoall_u1.parquet (same problems and order)" ;;
  *) echo "usage: $0 [gen|box] [--submit]" >&2; exit 2 ;;
esac
