#!/bin/bash
# a240b (12-04): two more one-variable arms (same scheme as a240_arm.sh; a78r/a203 are in use, so only env + call).
#   S1rcut = rl_TdecayB0r (a78r, cap 7,168) + PFX_BREAK_CUT=1: truncated right-first rows get the PFX_BREAK_W x2 again (pre-11-10 code).
#   S1asym = rl_TdecayB0W20 (a203, RL_PFX=20480) + PFX_RIGHT_CAP=7168: right-first rows longer than 7,168 count as truncated (reward 0);
#            wrong-first rows keep the full 20,480 cap.
# Usage: ARM=S1rcut SEED=3|5 bash a240b_arm.sh  ·  ARM=S1asym bash a240b_arm.sh   (LDIR = launcher dir, override only for a dry-run copy)
set -euo pipefail
LDIR=${LDIR:-/hdd_data/seungpil/scratch/analysis/u_checks_0925}
VX0="PFX_GUARD_ABS=9 PFX_TRUNC_R=0 MC_LEAN_LOGITS=1 MC_ENT_CHUNK=1"
export LSTEPS=20 TMPDIR=/hdd_data/seungpil/tmp TCTX=blind SEED=${SEED:-3} CUT_MAX=999
case "${ARM:?ARM}" in
  S1rcut) L=a78r_tdecay_long.sh; export VX="$VX0 PFX_BREAK_CUT=1" ;;
  S1asym) L=a203_ablate.sh; export RL_PFX=20480 VX="$VX0 PFX_RIGHT_CAP=7168" ;;
  S1asymx2) L=a203_ablate.sh; export RL_PFX=20480 VX="$VX0 PFX_RIGHT_CAP=7168 PFX_BREAK_CUT=1" ;;   # soft cap on right-first rows AND the x2 on them (the design reported to the user)
  *) echo "[a240b] unknown ARM=$ARM" >&2; exit 2 ;;
esac
export JOBNAME=rl_${ARM}_s${SEED}_L20 VNAME=$ARM VTAG=$(printf %s "$ARM" | tr 'A-Z' 'a-z')
cd /home/ubuntu/seungpil/metacognition-math
exec bash "$LDIR/$L"
