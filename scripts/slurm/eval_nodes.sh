#!/usr/bin/env bash
#SBATCH --partition=normal
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH --time=12:00:00
#SBATCH --comment="field=nlp;appl=pytorch"
#SBATCH --output=/scratch/x3900a01/seungpil/rlbt/logs/%x-%j.out
# Evaluations on several nodes, one worker per GPU. Every worker takes the next free line of the lists until none is left.
# usage: sbatch -J NAME --nodes=N eval_nodes.sh LIST [LIST ...]
set -uo pipefail
export REPO=${REPO:-$(cd "$(dirname "$(scontrol show job -o "$SLURM_JOB_ID" | grep -oP 'Command=\K\S+')")/../.." && pwd)}   # the code copy this job was submitted from
srun --cpus-per-task=72 bash "$REPO/scripts/slurm/eval_worker.sh" "$@"
