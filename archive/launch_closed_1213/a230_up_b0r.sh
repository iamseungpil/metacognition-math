#!/bin/bash
# a230 (11-26): upload merged B0r step 20 to HF rlbt-ckpt-archive/method_1125
D=/hdd_data/seungpil/scratch; N=TdecayB0r_s3_step20; M=$D/models/merged_${N}_step20
set -a; source /home/ubuntu/seungpil/.env; set +a
HF_HOME=$D/hf_home /hdd_data/seungpil/envs/verl09/bin/python - <<PY
import os
from huggingface_hub import HfApi
a=HfApi(token=os.environ["HF_TOKEN"])
a.upload_folder(folder_path="$M", path_in_repo="method_1125/merged_${N}_step20", repo_id="iamseungpil/rlbt-ckpt-archive")
print("OK", [f.path for f in a.list_repo_tree("iamseungpil/rlbt-ckpt-archive", path_in_repo="method_1125/merged_${N}_step20")])
PY
