# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a130_build_data.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""a130: shared train parquet for the public baselines (verl format).
Unique problems of mc_pfx_hedge_route.parquet; messages = mc.context chat messages ('plain'), the same ones
turn1_prompt renders, so train and eval prompts match. Run: python a130_build_data.py"""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import sys
import pandas as pd

import os; sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO))
from mc.context import build_math_prompt

SRC = (_ROOT + "/scratch/data/mc_pfx_hedge_route.parquet")
OUT = os.environ.get("RLBT_OUT", (_ROOT + "/scratch/data/pub_train_hedgeprobs.parquet"))

d = pd.read_parquet(SRC).drop_duplicates("problem").reset_index(drop=True)
assert d.groupby("problem").gold.nunique().max() == 1
rows = [{"data_source": "math_dapo",   # name only; scoring is the a130 reward fn (our grader), not data_source
         "prompt": build_math_prompt(r.problem, "plain"),
         "ability": "MATH",
         "reward_model": {"style": "rule", "ground_truth": str(r.gold)},
         "extra_info": {"index": i, "split": "train", "problem": r.problem}} for i, r in enumerate(d.itertuples())]
pd.DataFrame(rows).to_parquet(OUT, index=False)
print(f"[a130] unique problems={len(rows)} -> {OUT}")
