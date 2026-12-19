#!/usr/bin/env bash
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=24:00:00
#SBATCH --comment="field=nlp;appl=pytorch"
#SBATCH --output=/scratch/x3900a01/seungpil/rlbt/logs/%x-%j.out
# One GPU node, all tasks at the same time, one GPU per task (ROW@4 = one run on four GPUs).
#   usage: sbatch -J NAME --gres=gpu:N scripts/slurm/node.sh TASK [TASK ...]      (N = GPUs of all tasks together, at most 4)
#   TASK = train:ROW[@GPUS[:STEP]]  (STEP: stop at this step; A+B runs B after A on the same GPUs)  run row ROW of scripts/exp/experiments.tsv; it continues from its newest checkpoint
#        | smoke:ROW[@GPUS]   two steps of 32 problems of a control row (pub_<arm>), nothing kept; check a new row before train:
#        | eval:LIST           take evaluations from LIST (lines: NAME MODEL_DIR SAMPLES SET) until none is left; several tasks and jobs can share a LIST
#        | "sync:ARGS"         scripts/exp/hf_sync.py ARGS next to the other tasks; uses no GPU, so it never needs a job of its own
# A run that needs more than 24 hours is continued by submitting the same command again (never automatically).
set -uo pipefail
export REPO=${REPO:-$(cd "$(dirname "$(scontrol show job -o "$SLURM_JOB_ID" | grep -oP 'Command=\K\S+')")/../.." && pwd)}; cd "$REPO" || exit 2   # REPO = the code copy this job was submitted from
. scripts/exp/paths.sh
export RLBT_RAY_TMP=/tmp/sp_ray_$SLURM_JOB_ID HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
IFS=, read -ra GPUS <<<"${CUDA_VISIBLE_DEVICES:-0}"
gpus_of() { case "$1" in sync:*) echo 0 ;; *@*) local n=${1#*@}; echo "${n%%[:+]*}" ;; *) echo 1 ;; esac; }
need=0; for t in "$@"; do need=$((need + $(gpus_of "$t"))); done
[ $need -ge 1 ] && [ $need -le ${#GPUS[@]} ] || { echo "[node] the tasks need $need GPUs, the job has ${#GPUS[@]}" >&2; exit 2; }

run_task() { case "$1" in
  sync:*) local a; read -ra a <<<"${1#sync:}"; HF_HUB_OFFLINE=0 "$RLBT_ENV_VERL/bin/python" -u scripts/exp/hf_sync.py "${a[@]}" ;;
  *+*) run_task "${1%%+*}" && run_task "${1#*+}" ;;
  train:*@*) local row=${1#train:} n; n=${row##*@}; N_GPUS=${n%%:*} SAVE_FREQ=${SAVE_FREQ:-2} "$RLBT_ENV_VERL/bin/python" scripts/exp/exp.py "${row%@*}" --run $(case $n in *:*) echo "${n##*:}" ;; esac) ;;
  train:*) SAVE_FREQ=${SAVE_FREQ:-5} "$RLBT_ENV_VERL/bin/python" scripts/exp/exp.py "${1#train:}" --run ;;
  smoke:*) local row=${1#smoke:} n; n=${row##*@}; [ "$n" = "$row" ] && n=1   # two steps of 32 problems, nothing kept: the check before a new row
    ( export SMOKE=1 SMOKE_TB=32 N_GPUS=$n; bash -c "$("$RLBT_ENV_VERL/bin/python" scripts/exp/exp.py "${row%@*}" 2>/dev/null)" ) ;;
  eval:*) SLURM_LOCALID= bash scripts/slurm/eval_worker.sh "${1#eval:}" ;; *) echo "[node] unknown task $1" >&2; return 2 ;; esac; }

PIDS=(); i=0; g=0
NCPU=$(( $(nproc) / ${#GPUS[@]} )); mapfile -t CPUS < <(taskset -cp $$ | sed 's/.*: //' | tr ',' '\n' | awk -F- '{for (c = $1; c <= (NF > 1 ? $2 : $1); c++) print c}')
for t in "$@"; do
  log="$RLBT_LOGS/${SLURM_JOB_NAME}-${SLURM_JOB_ID}${NODE_TAG:+.$NODE_TAG}.$i.log"; n=$(gpus_of "$t"); own=$(IFS=,; echo "${CPUS[*]:$((g * NCPU)):$((n * NCPU))}"); dev=$(IFS=,; echo "${GPUS[*]:$g:$n}")
  echo "[node] $(date '+%F %T') $(hostname) gpu $dev: $t -> $log"
  ( export CUDA_VISIBLE_DEVICES=$dev; [ -z "$own" ] || taskset -cp "$own" "$BASHPID" >/dev/null; run_task "$t" ) > "$log" 2>&1 &
  PIDS+=($!); i=$((i + 1)); g=$((g + n)); sleep 20
done
rc=0; i=0
for p in "${PIDS[@]}"; do wait "$p"; r=$?; echo "[node] $(date '+%F %T') task $i ended rc=$r"; [ $r = 0 ] || rc=1; i=$((i + 1)); done
rm -rf "$RLBT_RAY_TMP"; exit $rc
