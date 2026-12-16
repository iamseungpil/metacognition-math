"""a265 (12-12) D2 pool: the problems of a problem list that have no base-model solutions yet.
usage: a265_pool.py [--plist clean_dapo.parquet] [--have gen_q4] [--out pool_rest_q4.parquet]   (paths relative to data/std3200/)
Problem list = any parquet with uid, problem, gold (default = the cleaned 12,313 list; a larger list later works the same).
Out: uid, problem, gold, pidx (0..n-1 in problem-list order; shard i of n = pidx % n == i). CPU only."""
import argparse, glob, json, os
import pandas as pd

O = "/hdd_data/seungpil/scratch/data/std3200/"
ab = lambda p: p if p.startswith("/") else O + p   # noqa: E731
ap = argparse.ArgumentParser()
ap.add_argument("--plist", default="clean_dapo.parquet"); ap.add_argument("--have", nargs="*", default=["gen_q4"])
ap.add_argument("--out", default="pool_rest_q4.parquet")
a = ap.parse_args()
pl = pd.read_parquet(ab(a.plist))[["uid", "problem", "gold"]]
assert pl.uid.is_unique, "problem list uids must be unique"
have = set()
for d in a.have:
    for f in glob.glob(ab(d) + "/*.jsonl"):
        have |= {json.loads(x)["uid"] for x in open(f) if x.strip()}
rest = pl[~pl.uid.isin(have)].reset_index(drop=True)
rest["pidx"] = range(len(rest))
out = ab(a.out)
if os.path.exists(out):
    old = pd.read_parquet(out)
    assert list(old.uid) == list(rest.uid), f"{out} exists with other problems/order — remove it or pick another --out"
else:
    rest.to_parquet(out, index=False)
print(json.dumps({"plist": ab(a.plist), "plist_rows": len(pl), "have_solutions": len(have & set(pl.uid)),
                  "have_not_in_plist": len(have - set(pl.uid)), "rest": len(rest), "out": out}))
