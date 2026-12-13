#!/bin/bash
# a250 (12-05) same-text PMI / entropy map on the 5 test sets for the current models (a250_pmi5.py = a132 with 5 sets), then the CPU summary.
# usage: bash a250_pmi5.sh RUN [RUN ...]   (RUN = eval name, e.g. f_TdecayB0r_s3_step20; merged model re-made from keep_hedge_m if deleted)
# If f_TdecayB0r_s3_step20 is in the list, also a174 top-k next-token probabilities on aime24:4 for it (fig:example b).
set -uo pipefail
cd /home/ubuntu/seungpil/metacognition-math
export PYTHONPATH=/home/ubuntu/seungpil/metacognition-math HF_HOME=/hdd_data/seungpil/scratch/hf_home HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TMPDIR=/hdd_data/seungpil/tmp
PY=/hdd_data/seungpil/envs/verl09/bin/python; D=/hdd_data/seungpil/scratch; O=$D/eval/a250_pmi5; mkdir -p $O $TMPDIR $D/analysis/a250_sec4
rc=0
for RUN in "$@"; do
  NAME=${RUN#f_}
  [ -s $O/${RUN}__on_base5.npz ] && { echo "[a250] $RUN already done"; continue; }
  M=$($PY -c "import json;print(json.load(open('$D/eval/${RUN}_aime24/meta.json'))['model_path'])")
  if ! ls $M/*safetensors* >/dev/null 2>&1; then
    A=$(ls -d $D/checkpoints/keep_hedge_m/$NAME/global_step_*/actor | head -1) || { echo "[a250] no actor for $NAME"; rc=3; continue; }
    M=$(flock $D/checkpoints/keep_hedge_m/$NAME.lock $PY -m mc.probe --merge_only $A | tail -1)
  fi
  ls $M/*safetensors* >/dev/null 2>&1 || { echo "[a250] no model: $M"; rc=3; continue; }
  A250_MODEL=$M $PY scripts/launch/a250_pmi5.py $RUN 2>&1 | grep -v -i "cached\|dataset\|Loading weights" | tail -3 || rc=1
  if [ "$RUN" = f_TdecayB0r_s3_step20 ] && [ ! -s $D/analysis/a250_sec4/topk_aime24_4_B0r.json ]; then
    A174_RUN=$M A174_OUT=$D/analysis/a250_sec4/topk_aime24_4_B0r.json $PY scripts/launch/a174_topk.py --win 600 2>&1 | tail -3
  fi
done
$PY scripts/launch/a250_pmi5_summary.py 2>&1 | tail -15
exit $rc
