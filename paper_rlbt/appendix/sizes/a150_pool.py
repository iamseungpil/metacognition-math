# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a150_pool.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""a150 step 3a: fixed-seed random 6,400 of the cleaned DAPO problems -> std3200/pool6400.parquet (columns uid, problem, gold, pidx)."""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import hashlib, json, random
import pandas as pd
O = (_ROOT + "/scratch/data/std3200/")
d = pd.read_parquet(O + "clean_dapo.parquet")
idx = random.Random(20261031).sample(range(len(d)), min(6400, len(d)))
p = d.iloc[idx].reset_index(drop=True); p["pidx"] = range(len(p))
p.to_parquet(O + "pool6400.parquet", index=False)
print(json.dumps({"clean": len(d), "pool": len(p), "sha256_sorted_uids": hashlib.sha256("\n".join(sorted(p.uid)).encode()).hexdigest()}))
