# [paper_rlbt] copy of /hdd_data/seungpil/tmp/rep/load.py (2026-11-09); only path lines differ (tests/check_copies.py).
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import json,collections
C=(_ROOT + "/scratch/checkpoints/")
P={"A":"mc_SPONT_PFX_gold_s3_r7168_t0_tr-0.5_bw2_rp0.25_ds0.5K32_tcblind_kl0_chi0.28_mb16_dapoHb_r7168b32",
"B":"mc_SPONT_PFX_gold_s3_r7168_t0_tr-0.5_bw2_rp0.25_ds0.5K32l0.25_tcblind_kl0_chi0.28_mb16_dapoHbd_r7168b32",
"G":"mc_SPONT_PFX_gold_s3_r7168_t0_tr-0.5_bw2_rp0.25_kl0_chi0.28_mb16_dapoHL_r7168b32"}
def load(k):
    rows=[json.loads(l) for l in open(C+P[k]+"/pfx_rollouts.jsonl")]
    # block index
    blk=-1;last=None
    for r in rows:
        if r['step']!=last: blk+=1; last=r['step']
        r['blk']=blk
    return rows
def canon(rows, last=True):
    """one block per step (last occurrence)"""
    pick={}
    for r in rows: pick[r['step']]=r['blk']  # last wins
    return [r for r in rows if pick[r['step']]==r['blk']]
