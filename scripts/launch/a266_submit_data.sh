#!/bin/bash
# a266 (12-12) = a265_submit_data.sh for the "DAPO as it is" list and a prompt variant. PRINTS the queue commands; --submit puts them in the queue
# (the lead decides; this agent never passes --submit).
#   gen PV : (CPU first) a266_pool.py --pv PV, then NS a266_gen.py shards. Measured on gen_q4: 800 problems ~52 min per GPU job (~15 problems/min).
#            plain: 12,597 new problems (17,397 minus the 4,800 of gen_q4), NS=12 -> ~1,050 per shard, ~1.1 GPU-h each.
#            base_boxed: all 17,397 problems, NS=16 -> ~1,090 per shard, ~1.2 GPU-h each (answer lengths under this prompt not measured yet).
#   box PV : after every gen shard log ends with "[a266-gen] done": CPU a266_pfx.py --texts_only, NB box-scoring parts (a266_box.sh, ~2 GPU-s per
#            problem -> ~9.5 GPU-h for ~17,000 problems; NB=8 -> ~1.2 h each), then CPU a266_pfx.py --cut commit and a266_pub_data.py.
# usage: bash a266_submit_data.sh gen|box plain|base_boxed [--submit]     (env NS, NB, PRI=139)
set -uo pipefail
WHAT=${1:-}; PV=${2:-}; SUB=${3:-}; PRI=${PRI:-139}; NB=${NB:-8}
case $PV in plain) NS=${NS:-12} ;; base_boxed) NS=${NS:-16} ;; *) echo "usage: $0 gen|box plain|base_boxed [--submit]" >&2; exit 2 ;; esac
R=/home/ubuntu/seungpil/metacognition-math; L=$R/scripts/launch; S=/hdd_data/seungpil/scratch/data/std3200
W=/hdd_data/seungpil/scratch/data/mc_pfx_dapoasis_${PV}_work; PY=/hdd_data/seungpil/envs/verl09/bin/python; PYQ=/hdd_data/seungpil/envs/simplerl/bin/python
ENV="PROMPT_VARIANT=$PV HF_HOME=/hdd_data/seungpil/scratch/hf_home HF_DATASETS_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 MC_EAGER=0 TMPDIR=/hdd_data/seungpil/tmp"
q() {   # NAME NEED_MB CMD
  echo "$PYQ $R/scripts/local/gpu_queue.py submit --name $1 --priority $PRI --need-mb $2 --cmd \"$3\""
  [ "$SUB" = --submit ] && $PYQ $R/scripts/local/gpu_queue.py submit --name "$1" --priority $PRI --need-mb "$2" --cmd "$3"
}
case $WHAT in
  gen) echo "# first (CPU): cd $R && CUDA_VISIBLE_DEVICES= $PY $L/a266_pool.py --pv $PV   # -> $S/pool_asis_$PV.parquet"
       [ "$SUB" = --submit ] && { mkdir -p $S/logs; [ -s $S/pool_asis_$PV.parquet ] || { echo "[a266] run a266_pool.py --pv $PV first" >&2; exit 3; }; }
       for i in $(seq 0 $((NS - 1))); do
         q a266_gen_${PV}_s$i 50000 "cd $R && $ENV $PY $L/a266_gen.py --pv $PV --model /hdd_data/seungpil/scratch/models/Qwen3-4B-Instruct-2507 --shard $i --nshard $NS >> $S/logs/gen_asis_${PV}_s$i.log 2>&1"
       done ;;
  box) echo "# first (CPU): cd $R && CUDA_VISIBLE_DEVICES= $PY $L/a266_pfx.py --pv $PV --texts_only"
       for i in $(seq 0 $((NB - 1))); do q a266_box_${PV}_p$i 70000 "bash $L/a266_box.sh $PV $i $NB >> $W/box_p$i.log 2>&1"; done
       echo "# then (CPU): cd $R && CUDA_VISIBLE_DEVICES= $PY $L/a266_pfx.py --pv $PV --cut commit --box_scores $W/box_*of$NB/box_scores.jsonl   # -> mc_pfx_dapoasis_$PV.parquet"
       echo "# then (CPU): cd $R && CUDA_VISIBLE_DEVICES= $PY $L/a266_pub_data.py --pv $PV   # -> pub_train_dapoasis_$PV.parquet (same rows and order)" ;;
  *) echo "usage: $0 gen|box plain|base_boxed [--submit]" >&2; exit 2 ;;
esac
