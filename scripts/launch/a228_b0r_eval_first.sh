#!/bin/bash
# a228 (11-25): GPU 7 only tonight. When TdecayB0r s3 step 20 is kept: submit f_ (AIME24/25, HMMT25) at p110, then sel_ (hdev, AIME26, HMMT26) at p109,
# and upload the merged step-20 weights to HF (rlbt-ckpt-archive/method_1125) as soon as the eval has merged them.
cd /home/ubuntu/seungpil/metacognition-math
D=/hdd_data/seungpil/scratch; KP=$D/checkpoints/keep_hedge; S=$D/analysis/u_checks_0925; N=TdecayB0r_s3_step20
until [ -e $KP/$N/.kept ]; do sleep 60; done
python scripts/local/gpu_queue.py submit --name f_$N --priority 110 --need-mb 70000 --cmd "bash $S/a117_full_eval.sh $N $KP/$N/actor" | tail -1
python scripts/local/gpu_queue.py submit --name sel_$N --priority 109 --need-mb 70000 --cmd "bash $S/a157_sel_eval.sh $N $KP/$N/actor" | tail -1
echo "$(date +%m-%d\ %H:%M) submitted evals for $N"
M=$D/models/merged_${N}_step20
until [ -s $M/model.safetensors ] || ls $M/*.safetensors >/dev/null 2>&1; do sleep 60; done; sleep 180
set -a; source /home/ubuntu/seungpil/.env; set +a
HF_HOME=$D/hf_home /hdd_data/seungpil/envs/verl09/bin/python - <<PY
import os
from huggingface_hub import HfApi
HfApi(token=os.environ["HF_TOKEN"]).upload_folder(folder_path="$M", path_in_repo="method_1125/merged_${N}_step20", repo_id="iamseungpil/rlbt-ckpt-archive")
print("uploaded merged_${N}_step20")
PY
echo "$(date +%m-%d\ %H:%M) HF upload done"
