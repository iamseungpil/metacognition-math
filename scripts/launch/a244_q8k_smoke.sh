#!/bin/bash
# a244 (12-04): 2-step memory smoke for thinking Qwen3-8B at response cap 20,480 (a212 item 2: 8B never ran at 20,480). Runs as the LEAD of a 2-GPU pair
#   (a171_submit_pair.sh; N_GPUS=2). Waits for its data (a244_q8k_data.sh output) inside this script, then calls the unchanged launcher in smoke mode:
#     grpo | rlrt : a176_pub_train.sh SMOKE=1 (2 steps, SMOKE_TB=8 prompts x 8, no save), same knobs as the 1.7B r20kw controls (PUB_THINK=true, RESP_LEN 20480)
#     B          : a211_train20k.sh SMOKE=1 MODE=B (stage A 2 steps, 32 problems x 8, no save), CTX_POLICY=cutprefix (MP 20,224), data = maxp20224t file
#   GPU memory of both cards is sampled every 20 s -> logs/a244_q8k_smoke_<ARM>.mem.csv; peak printed at the end.
# usage (queue pair only): ARM=grpo|rlrt|B bash a244_q8k_smoke.sh
set -uo pipefail
ARM=${ARM:?ARM}; D=/hdd_data/seungpil/scratch; A=$D/analysis/u_checks_0925; P=$D/data/pm893/q8k
W=$P/pm893_q8k_pub_train_w3200_maxp20224t.parquet; BT=$P/pm893_q8k_B_train_maxp20224t.parquet
export TMPDIR=/hdd_data/seungpil/tmp
: "${CUDA_VISIBLE_DEVICES:?run through the GPU queue}"
n=0; until [ -s $W ] && [ -s $BT ]; do [ $n -ge ${DATA_WAIT_MAX:-720} ] && { echo "[a244] data not ready after wait - exit"; exit 3; }; n=$((n + 1)); sleep 60; done
MEM=$D/logs/a244_q8k_smoke_$ARM.mem.csv
nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" -l 20 > $MEM 2>/dev/null & MP=$!
trap 'kill $MP 2>/dev/null || true' EXIT
case "$ARM" in
  grpo|rlrt)
    X="actor_rollout_ref.actor.self_distillation.full_logit_distillation=False"; [ $ARM = rlrt ] && X="actor_rollout_ref.actor.entropy_from_logits_with_chunking=True actor_rollout_ref.actor.entropy_checkpointing=True"
    cd $A && SMOKE=1 SMOKE_TB=8 MODEL_PATH=$D/models/Qwen3-8B N_GPUS=2 PUB_DATA=$W LPFX=pm893_q8k_r20kw_ KEEP_STEPS='20 40 60 100' RLRT_EPS=0.5 PUB_THINK=true \
      RESP_LEN=20480 A130_EXTRA="$X" ARM=$ARM SEED=3 bash a176_pub_train.sh; RC=$? ;;
  B)
    CTX_POLICY=cutprefix RL_PFX=20480 SMOKE=1 SMOKE_DATA=$BT DATA_OVERRIDE=$BT N_GPUS=2 JOBNAME=a244_q8k_smoke_B MN=q8k MODE=B SEED=3 LSTEPS=20 \
      bash $A/a211_train20k.sh; RC=$? ;;
  *) echo "ARM=grpo|rlrt|B" >&2; exit 2 ;;
esac
echo "[a244] smoke $ARM rc=$RC peak MiB per GPU: $(awk -F', ' '{if($3>m[$2])m[$2]=$3} END{for(g in m)printf "gpu%s=%s ",g,m[g]}' $MEM)"
exit $RC
