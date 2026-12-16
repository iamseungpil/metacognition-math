#!/bin/bash
# a254 (12-06): first-attempt arms on the .563 lineage = rl_TdecayB0r (a78r recipe, cap 7,168, 20 steps, keeps 10/20) + exactly one data change.
# Same shape as a240 S1wrong (a203 = a78r + TR_DATA). Baseline = rl_TdecayB0r seeds 3/5/7 (5-set .548/.555/.547).
#   S1zpair7  TR_DATA=mc_pfx_pair893_route.parquet   (563 problems get 1 wrong + 1 right first attempt; same 893 problems + shares)
#   S1zrot7   TR_DATA=mc_pfx_rot893_route.parquet    (all 2,704 stored attempts of the 893 problems; same problems + shares)
#   S1zref7   dry-run reference = baseline data (never queue)
# Usage: ARM=S1zpair7 bash a254_arm.sh · dry run: CUDA_VISIBLE_DEVICES="" PRINT_CMD=1 ARM=... bash a254_arm.sh
set -euo pipefail
LDIR=${LDIR:-/hdd_data/seungpil/scratch/analysis/u_checks_0925}
export LSTEPS=20 TMPDIR=/hdd_data/seungpil/tmp TCTX=blind SEED=${SEED:-3} CUT_MAX=999 VX="PFX_GUARD_ABS=9 PFX_TRUNC_R=0 MC_LEAN_LOGITS=1 MC_ENT_CHUNK=1"
unset TR_DATA S1_KEEPS COEF_B TRUNC BW REPC LRV ROLLN WKEY BN TB_OVERRIDE SMOKE SAVE_FREQ RL_PFX
DD=/hdd_data/seungpil/scratch/data
case "${ARM:?ARM}" in
  S1zpair7) export TR_DATA=$DD/mc_pfx_pair893_route.parquet ;;
  S1zrot7)  export TR_DATA=$DD/mc_pfx_rot893_route.parquet ;;
  S1zref7)  export TR_DATA=$DD/mc_pfx_hedge_route.parquet ;;
  *) echo "[a254] unknown ARM=$ARM" >&2; exit 2 ;;
esac
[ -s "$TR_DATA" ] || { echo "[a254] missing $TR_DATA" >&2; exit 3; }
export JOBNAME=rl_${ARM}_s${SEED}_L20 VNAME=$ARM VTAG=$(printf %s "$ARM" | tr 'A-Z' 'a-z')
cd /home/ubuntu/seungpil/metacognition-math
exec bash "$LDIR/a203t_ablate_keeps.sh"
