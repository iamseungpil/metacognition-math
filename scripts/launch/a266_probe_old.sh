#!/bin/bash
# a266 (12-12) instrument check of the prerequisite probe: the same gen2 + summ (a266_probe.py, arm A = main model + our prompt) on 256 rows
# drawn by sample_weight from the old RLBT training data (mc_pfx_hedge_route.parquet; its training logs gave 10.8-14 mixed groups of 32 at
# step 1). The rows file is built on CPU beforehand (probe_1212_old/A/rows.parquet). usage (GPU queue only): bash a266_probe_old.sh
set -euo pipefail
R=/home/ubuntu/seungpil/metacognition-math; O=/hdd_data/seungpil/scratch/analysis/probe_1212_old; PY=/hdd_data/seungpil/envs/verl09/bin/python
exec >> /hdd_data/seungpil/scratch/logs/a266_probe_old.log 2>&1
export A266_OUT=$O/ HF_HOME=/hdd_data/seungpil/scratch/hf_home HF_DATASETS_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 MC_EAGER=0 TMPDIR=/hdd_data/seungpil/tmp
cd $R; [ -s $O/A/rows.parquet ] || { echo "[a266-old] no rows file"; exit 3; }
[ -f $O/A/gen2.jsonl.done ] || $PY scripts/launch/a266_probe.py gen2 --arm A
$PY scripts/launch/a266_probe.py summ --arm A
echo "[a266-old] DONE"
