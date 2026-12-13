#!/bin/bash
# a246 (12-05): S1x loss arms = rl_TdecayB0r (a78r recipe, seed 3, 20 steps, keeps step 10 and 20) + exactly one loss key each.
# Launcher a78s_tdecay_long.sh = a78r copy where PFX_TRUNC / CLIP_HIGH come from S1_TRUNC / S1_CHI (defaults zero / 0.28 = a78r) and
# PRINT_CMD=1 prints both stage commands without running. C and D use derived yamls (configs/a246_*.yaml) via CONFIG_NAME.
#   S1xmask    PFX_TRUNC=mask        truncated rows out of group stats, outcome loss and token-mean denominator (teacher KL on them stays)
#   S1xsymclip CLIP_HIGH=0.2         symmetric clip .2/.2 (baseline .2/.28)
#   S1xfixnorm CONFIG_NAME=a246_fixnorm  loss_agg_mode seq-mean-token-sum-norm, loss_scale_factor 7168 (Dr. GRPO)
#   S1xnostd   CONFIG_NAME=a246_nostd    algorithm.norm_adv_by_std_in_grpo=false (Dr. GRPO)
# Usage: ARM=S1xmask bash a246_arm.sh   ·   dry run: CUDA_VISIBLE_DEVICES="" PRINT_CMD=1 ARM=S1xmask bash a246_arm.sh   (ARM=S1xbase = baseline)
set -euo pipefail
LDIR=${LDIR:-/hdd_data/seungpil/scratch/analysis/u_checks_0925}
export LSTEPS=20 TMPDIR=/hdd_data/seungpil/tmp TCTX=blind SEED=3 CUT_MAX=999 VX="PFX_GUARD_ABS=9 PFX_TRUNC_R=0 MC_LEAN_LOGITS=1 MC_ENT_CHUNK=1"
unset S1_TRUNC S1_CHI CONFIG_NAME
case "${ARM:?ARM}" in
  S1xbase)    ;;                                  # dry-run reference only (= rl_TdecayB0r env), never queued
  S1xmask)    export S1_TRUNC=mask ;;
  S1xsymclip) export S1_CHI=0.2 ;;
  S1xfixnorm) export CONFIG_NAME=a246_fixnorm ;;
  S1xnostd)   export CONFIG_NAME=a246_nostd ;;
  *) echo "[a246] unknown ARM=$ARM" >&2; exit 2 ;;
esac
export JOBNAME=rl_${ARM}_s3_L20 VNAME=$ARM VTAG=$(printf %s "$ARM" | tr 'A-Z' 'a-z')
cd /home/ubuntu/seungpil/metacognition-math
exec bash "$LDIR/a78s_tdecay_long.sh"
