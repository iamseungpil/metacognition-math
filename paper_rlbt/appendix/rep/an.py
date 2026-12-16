# [paper_rlbt] copy of /hdd_data/seungpil/tmp/rep/an.py (2026-11-09); only path lines differ (tests/check_copies.py).
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import os, json, collections, hashlib, re, statistics as st, itertools
os.environ["HF_HOME"]=(_ROOT + "/scratch/hf_home"); os.environ["HF_DATASETS_OFFLINE"]="1"; os.environ["HF_HUB_OFFLINE"]="1"
import numpy as np, pandas as pd
from load import *
d=pd.read_parquet((_ROOT + '/scratch/data/mc_pfx_hedge_route.parquet'))
W={e['pfx_id']:float(e['sample_weight']) for e in d.extra_info}
PI={e['pfx_id']:e['problem_idx'] for e in d.extra_info}
UID={e['pfx_id']:e['problem_uid'] for e in d.extra_info}
heavy={u for u,w in W.items() if w>5}
cls=lambda u:'heavy' if u in heavy else ('mid' if W[u]>.6 else 'low')
print("rows",len(W),"problems",len(set(PI.values())),"heavy rows",len(heavy),"heavy problems",len({PI[u] for u in heavy}))
tot=sum(W.values()); print("heavy mass",sum(W[u] for u in heavy)/tot, "classes",collections.Counter(cls(u) for u in W))
runs={k:canon(load(k)) for k in "ABG"}
# combined B trajectory: A steps1-10 + B 11..69 ; G steps 1..92
runs["B"]=[r for r in runs["A"]]+runs["B"]
def draws(rows,smax):
    c=collections.Counter(); seen=set()
    cnt=collections.Counter((r['step'],r['uid']) for r in rows if r['step']<=smax)
    for (s,u),n in cnt.items(): c[u]+=n/8
    return c
out={}
for k in "BG":
    for smax in (20,40,60):
        c=draws(runs[k],smax)
        h=[c[u] for u in heavy]; l=[c[u] for u in W if u not in heavy]
        tot=sum(c.values()); hs=sum(h)
        top=sorted(c.values(),reverse=True)
        n=len(W); top5=sum(sorted((c[u] for u in W),reverse=True)[:int(.05*n)])
        print(k,smax,"total draws",tot,"heavy share %.3f"%(hs/tot),"heavy mean %.2f max %d | other mean %.2f max %d | zero-draw rows %d/%d | top5%% share %.3f"%(np.mean(h),max(h),np.mean(l),max(l),sum(1 for u in W if c[u]==0),n,top5/tot))
        # distribution heavy
        print("   heavy draws quantiles",np.percentile(h,[0,25,50,75,100]), "light quantiles",np.percentile(l,[0,25,50,75,100]), "mid/low mean", np.mean([c[u] for u in W if cls(u)=='mid']), np.mean([c[u] for u in W if cls(u)=='low']))
