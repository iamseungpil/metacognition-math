#!/bin/bash
# a240 (12-04): S1 one-variable arms off the baseline rl_TdecayB0r (a78r recipe: cap 7,168, teacher 1 → .25 after step 10, K=32,
# 32 problems x 8, LR 1e-6, mc_pfx_hedge_route + sample_weight). Seed 3, 20 steps, keeps step 10 and 20 (keep_hedge/<ARM>_s3_step{10,20}).
# Each arm = baseline + exactly one change. a78r/a203 are in use, so this file only sets env and calls them (a203 = a78r + TR_DATA/WKEY, same
# defaults). Usage: ARM=S1wrong bash a240_arm.sh   (LDIR = launcher dir, override only for a dry-run copy)
set -euo pipefail
LDIR=${LDIR:-/hdd_data/seungpil/scratch/analysis/u_checks_0925}
VX0="PFX_GUARD_ABS=9 PFX_TRUNC_R=0 MC_LEAN_LOGITS=1 MC_ENT_CHUNK=1"
export LSTEPS=20 TMPDIR=/hdd_data/seungpil/tmp TCTX=blind SEED=3 CUT_MAX=999 VX="$VX0"
L=a78r_tdecay_long.sh
case "${ARM:?ARM}" in
  S1wrong)   L=a203_ablate.sh; export TR_DATA=/hdd_data/seungpil/scratch/data/mc_pfx_hedge_route_wrongonly.parquet ;;  # correct-first rows weight 0
  S1unif)    L=a203_ablate.sh; export WKEY=uniform_none ;;          # no sample_weight → verl default uniform sampler
  S1tcorr)   VX="$VX0 PFX_OPSD_ROWS=correct" ;;                    # teacher KL only on reward-1 continuations
  S1nocut)   VX="$VX0 PFX_OPSD_NOCUT=1" ;;                         # teacher KL off on truncated continuations
  S1cap5)    export RL_PFX=5120 ;;                                 # response cap 5,120
  S1k100)    VX="$VX0 PFX_OPSD_K=100" ;;                           # teacher top-K 100
  S1placebo) export TCTX=other ;;                                  # blind teacher sees another problem of the batch
  *) echo "[a240] unknown ARM=$ARM" >&2; exit 2 ;;
esac
export JOBNAME=rl_${ARM}_s3_L20 VNAME=$ARM VTAG=$(printf %s "$ARM" | tr 'A-Z' 'a-z')
cd /home/ubuntu/seungpil/metacognition-math
exec bash "$LDIR/$L"
