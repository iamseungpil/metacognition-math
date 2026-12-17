#!/usr/bin/env bash
#SBATCH --partition=normal
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH --time=24:00:00
#SBATCH --comment="field=nlp;appl=pytorch"
#SBATCH --output=/scratch/x3900a01/seungpil/rlbt/logs/%x-%j.out
# Several training runs in one job: every argument is the task of one node (scripts/slurm/node.sh). One run that fails does not stop the others.
# usage: sbatch -J NAME --nodes=N train_nodes.sh TASK_OF_NODE_1 ... TASK_OF_NODE_N
set -uo pipefail
export REPO=${REPO:-$(cd "$(dirname "$(scontrol show job -o "$SLURM_JOB_ID" | grep -oP 'Command=\K\S+')")/../.." && pwd)}   # the code copy this job was submitted from
[ $# = "${SLURM_JOB_NUM_NODES:-0}" ] || { echo "[nodes] $# tasks for ${SLURM_JOB_NUM_NODES:-0} nodes" >&2; exit 2; }
PIDS=(); i=0; rc=0
for t in "$@"; do
  NODE_TAG=n$i srun --nodes=1 --ntasks=1 --relative=$i --gres=gpu:4 --cpus-per-task=288 bash "$REPO/scripts/slurm/node.sh" "$t" & PIDS+=($!); i=$((i + 1))
done
for p in "${PIDS[@]}"; do wait "$p" || rc=1; done
exit $rc
