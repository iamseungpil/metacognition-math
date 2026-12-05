#!/bin/bash
# a226b (11-25, need-mb 70000 so GPUs 4-7 fit): when TdecayB0r s3 step 20 is kept, merge it (own alias, no race with the eval merge) and submit "teacher off" = a225 COEF=0,
# rest = B0 recipe (cap 7,168, MP 9000, K 32, same data/weights). 20 more steps -> global 30/40. Evals by a220b.
set -euo pipefail
cd /home/ubuntu/seungpil/metacognition-math
D=/hdd_data/seungpil/scratch; KP=$D/checkpoints/keep_hedge; S=$D/analysis/u_checks_0925; N=TdecayB0r_s3_step20
until [ -e $KP/$N/.kept ]; do sleep 120; done
G=$D/checkpoints/keep_hedge_m/TdecayB0rI_s3_step20/global_step_20; mkdir -p $G; ln -sfn $KP/$N/actor $G/actor
export TMPDIR=/hdd_data/seungpil/tmp HF_HOME=$D/hf_home
M=$(CUDA_VISIBLE_DEVICES= /hdd_data/seungpil/envs/verl09/bin/python -m mc.probe --merge_only $G/actor | tail -1)
[ -s $M/model.safetensors ] || { echo "merge failed: $M"; exit 3; }
CMD="export LSTEPS=20; cd /home/ubuntu/seungpil/metacognition-math && TMPDIR=/hdd_data/seungpil/tmp COEF=0 DEC=10 RL_PFX=7168 MP_OVR=9000 SEED=3 CUT_MAX=999 TCTX=blind VNAME=ToffB0r VTAG=b0roff VX=\"PFX_GUARD_ABS=9 PFX_TRUNC_R=0 MC_LEAN_LOGITS=1 MC_ENT_CHUNK=1\" TR_DATA=$D/data/mc_pfx_hedge_route.parquet R2_MODEL=$M JOBNAME=rl_ToffB0r_s3_L20 bash $S/a225_round_coef.sh"
python scripts/local/gpu_queue.py submit --name rl_ToffB0r_s3_L20 --priority 109 --need-mb 70000 --cmd "$CMD" | tail -1
setsid nohup bash $S/a220b_eval_wait.sh ToffB0r 3 "10 20" > $D/logs/wait_ToffB0r.log 2>&1 < /dev/null &
echo "$(date +%m-%d\ %H:%M) submitted rl_ToffB0r_s3_L20 from $M"
