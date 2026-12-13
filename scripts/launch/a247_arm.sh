#!/bin/bash
# a247 (12-05): S1x data arms = rl_TdecayB0r (a78r recipe, seed 3, 20 steps, keeps step 10 and 20) + exactly one data change each.
# Launcher a78t_tdecay_data.sh = a78s copy where the train parquet comes from S1_DATA (a78s hard-codes mc_pfx_hedge_route) and the stage-B
# keep list from S1_KEEPS; both unset = a78s. Data built by scripts/launch/a247_data.py (same sample_weight formula, route_blind = a117 hedge flag).
#   S1xwide  S1_DATA=mc_pfx_wide_route.parquet  all 5,757 pool rows / 1,962 problems (no 595+595 hedge selection)
#   S1xpair  S1_DATA=mc_pfx_pair_route.parquet  1,128 problems x (1 wrong + 1 right) = 2,256 rows, weights re-normalised 50:50 inside the file
# Usage: ARM=S1xwide bash a247_arm.sh   ·   dry run: CUDA_VISIBLE_DEVICES="" PRINT_CMD=1 ARM=S1xwide bash a247_arm.sh   (ARM=S1xbase = baseline)
#   L=40 -> 40 steps, keeps 10/20/30/40 (one key; default L=20 keeps 10/20).
set -euo pipefail
LDIR=${LDIR:-/hdd_data/seungpil/scratch/analysis/u_checks_0925}
L=${L:-20}; case "$L" in 20) KEEPS="20" ;; 40) KEEPS="20 30 40" ;; *) echo "[a247] L must be 20 or 40" >&2; exit 2 ;; esac
export LSTEPS=$L S1_KEEPS="$KEEPS" TMPDIR=/hdd_data/seungpil/tmp TCTX=blind SEED=3 CUT_MAX=999 VX="PFX_GUARD_ABS=9 PFX_TRUNC_R=0 MC_LEAN_LOGITS=1 MC_ENT_CHUNK=1"
unset S1_TRUNC S1_CHI CONFIG_NAME S1_DATA
DD=/hdd_data/seungpil/scratch/data
case "${ARM:?ARM}" in
  S1xbase) ;;                                   # dry-run reference only (= rl_TdecayB0r env), never queued
  S1xwide) export S1_DATA=$DD/mc_pfx_wide_route.parquet ;;
  S1xpair) export S1_DATA=$DD/mc_pfx_pair_route.parquet ;;
  *) echo "[a247] unknown ARM=$ARM" >&2; exit 2 ;;
esac
[ -z "${S1_DATA:-}" ] || [ -s "$S1_DATA" ] || { echo "[a247] missing $S1_DATA (run scripts/launch/a247_data.py)" >&2; exit 3; }
export JOBNAME=rl_${ARM}_s3_L$L VNAME=$ARM VTAG=$(printf %s "$ARM" | tr 'A-Z' 'a-z')
cd /home/ubuntu/seungpil/metacognition-math
exec bash "$LDIR/a78t_tdecay_data.sh"
