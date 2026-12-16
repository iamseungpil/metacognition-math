"""a265 (12-12) D4: train parquet for the public-code arms (a176/a130), same schema as pub_train_hedgeprobs(_w3200) (builder a130_build_data.py:
data_source, prompt = mc.context.build_math_prompt(problem, 'plain'), ability, reward_model{style, ground_truth}, extra_info{index, split, problem}).
ONE row per problem, no repetition (a207 made w3200 by repeating rows as weights; here every problem has one row = uniform).
The pipeline draws with verl's RandomSampler (data.shuffle=True, seed = data.seed): one epoch = a seeded permutation without replacement,
so 200 steps x 32 = 6,400 draws are 6,400 distinct problems as long as the file has >= 6,400 rows.
--match <rlbt prefix parquet> (default): the problems of that file in its row order -> with the same seed and the same row count both
  samplers produce the same permutation, so GRPO/RLSD/RLRT and RLBT see the same problems at each step (if torch.randperm agrees across the two envs).
--all: every problem of --plist instead.
usage: a265_pub_data.py [--match mc_pfx_dapoall_u1.parquet | --all [--plist ...]] [--out pub_train_dapoall_u1.parquet]   CPU only, verl09 python."""
import argparse, json, sys
sys.path.insert(0, "/home/ubuntu/seungpil/metacognition-math")
import pandas as pd
from mc.context import build_math_prompt

D = "/hdd_data/seungpil/scratch/data/"
ab = lambda p: p if p.startswith("/") else D + p   # noqa: E731
ap = argparse.ArgumentParser()
ap.add_argument("--match", default="mc_pfx_dapoall_u1.parquet"); ap.add_argument("--all", action="store_true")
ap.add_argument("--plist", default="std3200/clean_dapo.parquet"); ap.add_argument("--out", default="")
a = ap.parse_args()
src = ab(a.plist) if a.all else ab(a.match)
d = pd.read_parquet(src)
if not a.all:
    assert d["problem"].is_unique, "match file must have one row per problem"
out = ab(a.out or ("pub_train_dapoall_full.parquet" if a.all else a.match.split("/")[-1].replace("mc_pfx_", "pub_train_")))
rows = [{"data_source": "math_dapo", "prompt": build_math_prompt(r.problem, "plain"), "ability": "MATH",
         "reward_model": {"style": "rule", "ground_truth": str(r.gold)},
         "extra_info": {"index": i, "split": "train", "problem": r.problem}} for i, r in enumerate(d.itertuples())]
pd.DataFrame(rows).to_parquet(out, index=False)
summ = dict(src=src, rows=len(rows), draws_200x32=6400, repeats_in_200_steps=max(0, 6400 - len(rows)), out=out)
open(out.replace(".parquet", ".summary.json"), "w").write(json.dumps(summ, indent=1))
print(json.dumps(summ))
