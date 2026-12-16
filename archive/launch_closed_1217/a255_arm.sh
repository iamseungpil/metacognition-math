#!/bin/bash
# a255 (12-06): hyper-parameter arms on the .563 lineage = rl_TdecayB0r (a78r recipe, cap 7,168, K=32, teacher 1 -> .25, 20 steps) + one change.
# Same shape as a240 (S1k100, S1cap5). Baseline rl_TdecayB0r s3: AIME-3 .659, 5-set .548.
#   S1zt3   teacher x3   (COEF_A=3   COEF_B=0.75)   via a235 (= a203 + COEF_A)
#   S1zt05  teacher x0.5 (COEF_A=0.5 COEF_B=0.125)  via a235
#   S1zk8   teacher top-K 8 (VX += PFX_OPSD_K=8)    via a78r
set -euo pipefail
LDIR=${LDIR:-/hdd_data/seungpil/scratch/analysis/u_checks_0925}
VX0="PFX_GUARD_ABS=9 PFX_TRUNC_R=0 MC_LEAN_LOGITS=1 MC_ENT_CHUNK=1"
export LSTEPS=20 TMPDIR=/hdd_data/seungpil/tmp TCTX=blind SEED=3 CUT_MAX=999 VX="$VX0"
unset TR_DATA S1_KEEPS COEF_A COEF_B TRUNC BW REPC LRV ROLLN WKEY BN TB_OVERRIDE SMOKE SAVE_FREQ RL_PFX
case "${ARM:?ARM}" in
  S1zt3)  L=/home/ubuntu/seungpil/metacognition-math/scripts/launch/a235_tdecay_coefA.sh; export COEF_A=3 COEF_B=0.75 ;;
  S1zt05) L=/home/ubuntu/seungpil/metacognition-math/scripts/launch/a235_tdecay_coefA.sh; export COEF_A=0.5 COEF_B=0.125 ;;
  S1zk8)  L=$LDIR/a78r_tdecay_long.sh; VX="$VX0 PFX_OPSD_K=8" ;;
  *) echo "[a255] unknown ARM=$ARM" >&2; exit 2 ;;
esac
export JOBNAME=rl_${ARM}_s3_L20 VNAME=$ARM VTAG=$(printf %s "$ARM" | tr 'A-Z' 'a-z')
cd /home/ubuntu/seungpil/metacognition-math
exec bash "$L"
