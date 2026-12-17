#!/usr/bin/env bash
#SBATCH --job-name=sp_setup
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --time=10:00:00
#SBATCH --comment="field=nlp;appl=pytorch"
#SBATCH --output=/scratch/x3900a01/seungpil/rlbt/logs/%x-%j.out
# One-time setup on a GPU node: download the checkpoints and build both Python environments in parallel.
set -uo pipefail
REPO=$(cd "$(dirname "$(scontrol show job -o "$SLURM_JOB_ID" | grep -oP 'Command=\K\S+')")/../.." && pwd); . "$REPO/scripts/exp/paths.sh"; LOGS=$RLBT_ROOT/logs
echo "node $(hostname) start $(date '+%F %T')"
python3 -u "$RLBT_KEEP/fetch/fetch.py" core eval curve size > "$LOGS/fetch.log" 2>&1 & FETCH=$!
bash "$REPO/env/build.sh" rlbt   > "$LOGS/env_rlbt.log" 2>&1 & A=$!
bash "$REPO/env/build.sh" public > "$LOGS/env_public.log" 2>&1 & B=$!
rc=0
wait $A || { echo "environment rlbt failed"; rc=1; }
wait $B || { echo "environment public failed"; rc=1; }
echo "environments done $(date '+%T') rc=$rc"
wait $FETCH || { echo "download incomplete"; rc=1; }
echo "end $(date '+%F %T') rc=$rc"; exit $rc
