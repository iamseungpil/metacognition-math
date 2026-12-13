#!/bin/bash
# a266 (12-12): gen2 + summ of a266_probe.py (arm A = main model + our prompt) on a rows file built beforehand: <DIR>/A/rows.parquet.
# Used for the screening parts (a266_screen_rows.py). usage (GPU queue only): bash a266_probe_dir.sh <DIR>
set -euo pipefail
O=${1:?DIR}; R=/home/ubuntu/seungpil/metacognition-math; PY=/hdd_data/seungpil/envs/verl09/bin/python
exec >> $O/job.log 2>&1
export A266_OUT=${O%/}/ HF_HOME=/hdd_data/seungpil/scratch/hf_home HF_DATASETS_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 MC_EAGER=0 TMPDIR=/hdd_data/seungpil/tmp
cd $R; [ -s ${O%/}/A/rows.parquet ] || { echo "[a266-dir] no rows file"; exit 3; }
[ -f ${O%/}/A/gen2.jsonl.done ] || $PY scripts/launch/a266_probe.py gen2 --arm A
$PY scripts/launch/a266_probe.py summ --arm A
echo "[a266-dir] DONE"
