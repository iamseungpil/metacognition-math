#!/usr/bin/env bash
# Give the idle GPUs of a running job of mine work: one evaluation worker per GPU with less than 5 GB in use, on every node of the job.
#   usage: bash scripts/slurm/fill.sh JOBID LIST [LIST ...]      (run on a debug node; the workers end when the lists are done)
# One srun step per node: a step over several nodes asks for the interconnect, which fails for a job whose nodes are all busy.
set -uo pipefail
JOB=$1; shift; REPO=${REPO:-$(cd "$(dirname "$(scontrol show job -o "$JOB" | grep -oP 'Command=\K\S+')")/../.." && pwd)}   # the code copy job JOB runs from
W='unset SLURM_LOCALID; for g in 0 1 2 3; do [ "$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 5000 ] || continue
  echo "[fill] $(hostname) gpu $g"; CUDA_VISIBLE_DEVICES=$g taskset -c $((g * 72))-$((g * 72 + 71)) bash '"$REPO"'/scripts/slurm/eval_worker.sh "$@" & done; wait'
for n in $(scontrol show hostnames "$(squeue -h -j "$JOB" -o %N)"); do
  env -u REPO $(env | grep -oE '^RLBT_[A-Z_0-9]+' | sed 's/^/-u /') srun --jobid="$JOB" --overlap --nodes=1 --ntasks=1 --nodelist="$n" --gres=gpu:4 --cpus-per-task=288 bash -c "$W" fill "$@" &
  sleep 3
done; wait
