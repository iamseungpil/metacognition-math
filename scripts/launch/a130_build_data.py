"""a130: shared train parquet for the public baselines (verl format).
Unique problems of mc_pfx_hedge_route.parquet; messages = mc.context chat messages ('plain'), the same ones
turn1_prompt renders, so train and eval prompts match. Run: python a130_build_data.py"""
import sys
import pandas as pd

sys.path.insert(0, "/home/ubuntu/seungpil/metacognition-math")
from mc.context import build_math_prompt

SRC = "/hdd_data/seungpil/scratch/data/mc_pfx_hedge_route.parquet"
OUT = "/hdd_data/seungpil/scratch/data/pub_train_hedgeprobs.parquet"

d = pd.read_parquet(SRC).drop_duplicates("problem").reset_index(drop=True)
assert d.groupby("problem").gold.nunique().max() == 1
rows = [{"data_source": "math_dapo",   # name only; scoring is the a130 reward fn (our grader), not data_source
         "prompt": build_math_prompt(r.problem, "plain"),
         "ability": "MATH",
         "reward_model": {"style": "rule", "ground_truth": str(r.gold)},
         "extra_info": {"index": i, "split": "train", "problem": r.problem}} for i, r in enumerate(d.itertuples())]
pd.DataFrame(rows).to_parquet(OUT, index=False)
print(f"[a130] unique problems={len(rows)} -> {OUT}")
