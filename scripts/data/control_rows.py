"""a266 (12-12) = a265_pub_data.py with the prompt variant (--pv, required): train parquet for the public-code arms (a176), schema of
pub_train_hedgeprobs (a130_build_data.py): data_source, prompt = mc.context.build_math_prompt(problem, pv), ability, reward_model{style, ground_truth},
extra_info{index, split, problem}. ONE row per row of the match file, same order, no repetition.
--match (default mc_pfx_dapoasis_<pv>.parquet): with the same seed and row count both samplers (verl RandomSampler, data.shuffle=True, seed = data.seed)
  draw the same permutation, so the controls and RLBT see the same problems at each step. gold = the match row's extra_info.gold (its own record).
  Rows may repeat a problem text (dapo_asis keeps prompts that differ only in whitespace); the match is row by row, not by text.
--all: every problem of --plist (default std3200/dapo_asis.parquet) instead.
usage: scripts/data/control_rows.py --pv PV [--match ... | --all [--plist ...]] [--out pub_train_dapoasis_<pv>.parquet]   CPU only, verl09 python."""
import argparse, json, os, sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from scripts.exp.paths import P
import pandas as pd

D = P["data"] + "/"
ab = lambda p: p if p.startswith("/") else D + p   # noqa: E731
ap = argparse.ArgumentParser()
ap.add_argument("--pv", required=True, choices=("plain", "base_boxed"))
ap.add_argument("--match", default=""); ap.add_argument("--all", action="store_true")
ap.add_argument("--plist", default="std3200/dapo_asis.parquet"); ap.add_argument("--out", default="")
a = ap.parse_args()
os.environ["PROMPT_VARIANT"] = a.pv
from mc.context import build_math_prompt  # noqa: E402
src = ab(a.plist) if a.all else ab(a.match or f"mc_pfx_dapoasis_{a.pv}.parquet")
assert a.all or a.pv in src.split("/")[-1], f"match file is not a {a.pv} file: {src}"
d = pd.read_parquet(src)
if a.all:
    probs, golds = list(d.problem), [str(g) for g in d.gold]
else:
    ext = [dict(e) for e in d.extra_info]
    assert all(e.get("prompt_variant", a.pv) == a.pv for e in ext), "match file rows carry another prompt_variant"
    probs, golds = list(d.problem), [str(e["gold"]) for e in ext]
out = ab(a.out or (f"pub_train_dapoasis_{a.pv}_all.parquet" if a.all else f"pub_train_dapoasis_{a.pv}.parquet"))
assert a.pv in out.split("/")[-1], f"--out must carry the variant name {a.pv}: {out}"
rows = [{"data_source": "math_dapo", "prompt": build_math_prompt(p, a.pv), "ability": "MATH",
         "reward_model": {"style": "rule", "ground_truth": g},
         "extra_info": {"index": i, "split": "train", "problem": p}} for i, (p, g) in enumerate(zip(probs, golds))]
pd.DataFrame(rows).to_parquet(out, index=False)
summ = dict(pv=a.pv, src=src, rows=len(rows), distinct_texts=len(set(probs)), draws_200x32=6400, repeats_in_200_steps=max(0, 6400 - len(rows)), out=out)
open(out.replace(".parquet", ".summary.json"), "w").write(json.dumps(summ, indent=1))
print(json.dumps(summ))
