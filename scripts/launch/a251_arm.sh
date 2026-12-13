#!/bin/bash
# a251 (12-06): S1yrot20 (all stored first attempts per problem, a251_data.py) and S1ypair20 = rl_TdecayB0W20_s3_L100 (a203, RL_PFX=20480, 100 steps, sample_weight) + exactly one data change, 40 steps.
# Launcher a203t_ablate_keeps.sh = a203 copy with S1_KEEPS (stage-B keep list) and PRINT_CMD; both unset = a203. Data = scripts/launch/a249_data.py:
#   S1ypair20  TR_DATA=mc_pfx_pair893_route.parquet  same 893 problems + same per-problem draw share as the baseline/controls;
#              563 paired problems -> 1 wrong + 1 right first attempt (share split 50:50), 330 unpaired problems unchanged (1,518 rows).
# Usage: ARM=S1ypair20 bash a249_arm.sh  ·  dry run: CUDA_VISIBLE_DEVICES="" PRINT_CMD=1 ARM=S1ypair20 bash a249_arm.sh
#   ARM=B0W20ref = dry-run reference with the baseline's env (100 steps, keeps 20..100, mc_pfx_hedge_route); never queue it.
set -euo pipefail
LDIR=${LDIR:-/hdd_data/seungpil/scratch/analysis/u_checks_0925}
export TMPDIR=/hdd_data/seungpil/tmp RL_PFX=20480 SEED=3 CUT_MAX=999 TCTX=blind VX="PFX_GUARD_ABS=9 PFX_TRUNC_R=0 MC_LEAN_LOGITS=1 MC_ENT_CHUNK=1"
unset TR_DATA S1_KEEPS COEF_B TRUNC BW REPC LRV ROLLN WKEY BN TB_OVERRIDE SMOKE SAVE_FREQ
DD=/hdd_data/seungpil/scratch/data
case "${ARM:?ARM}" in
  B0W20ref) export LSTEPS=100 JOBNAME=rl_TdecayB0W20_s3_L100 VNAME=TdecayB0W20 VTAG=b0w20 ;;
  S1yrot20) export LSTEPS=40 S1_KEEPS="20 30 40" TR_DATA=$DD/mc_pfx_rot893_route.parquet
             export JOBNAME=rl_${ARM}_s3_L40 VNAME=$ARM VTAG=$(printf %s "$ARM" | tr 'A-Z' 'a-z') ;;
  *) echo "[a251] unknown ARM=$ARM" >&2; exit 2 ;;
esac
[ -z "${TR_DATA:-}" ] || [ -s "$TR_DATA" ] || { echo "[a251] missing $TR_DATA (run scripts/launch/a249_data.py)" >&2; exit 3; }
cd /home/ubuntu/seungpil/metacognition-math
exec bash "$LDIR/a203t_ablate_keeps.sh"
