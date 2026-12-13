#!/bin/bash
# a266 (12-12) prerequisite probe, one GPU queue job per arm: gen1 (B/C/D only; A reuses std3200/gen_q4) -> rows -> gen2 -> summ.
# Resumable: a stage is skipped when its <output>.done exists; gen1/gen2 also continue a partial jsonl. Env = a265_submit_data.sh gen jobs.
# Outputs /hdd_data/seungpil/scratch/analysis/probe_1212/<ARM>/, log /hdd_data/seungpil/scratch/logs/a266_probe_<ARM>.log.
# usage (GPU queue only): bash a266_probe.sh A|B|C|D
set -euo pipefail
ARM=${1:?ARM A|B|C|D}; case $ARM in A|B|C|D) ;; *) echo "bad arm $ARM" >&2; exit 2 ;; esac
R=/home/ubuntu/seungpil/metacognition-math; O=/hdd_data/seungpil/scratch/analysis/probe_1212; PY=/hdd_data/seungpil/envs/verl09/bin/python
LOG=/hdd_data/seungpil/scratch/logs/a266_probe_$ARM.log; mkdir -p $O/$ARM /hdd_data/seungpil/tmp; exec >> $LOG 2>&1
export HF_HOME=/hdd_data/seungpil/scratch/hf_home HF_DATASETS_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 MC_EAGER=0 TMPDIR=/hdd_data/seungpil/tmp
cd $R
run() { echo "[a266] $(date +%m-%d_%H:%M) $ARM $1 start"; $PY scripts/launch/a266_probe.py "$@"; echo "[a266] $(date +%m-%d_%H:%M) $ARM $1 end"; }
[ -f $O/pool600.parquet.done ] || run pool
[ $ARM = A ] || [ -f $O/$ARM/gen1.jsonl.done ] || run gen1 --arm $ARM
[ -f $O/$ARM/rows.parquet.done ] || run rows --arm $ARM
[ -f $O/$ARM/gen2.jsonl.done ] || run gen2 --arm $ARM
run summ --arm $ARM
du -sh $O/$ARM
echo "[a266] $ARM DONE"
