"""a266 (12-12) = a265_pool.py for the "DAPO as it is" list and a prompt variant. The problems of a problem list that have no base-model solutions yet.
usage: scripts/data/pool.py --pv plain|base_boxed [--plist dapo_asis.parquet] [--have DIR ..] [--out pool_asis_<pv>.parquet]   (paths relative to data/std3200/)
--have default: plain -> gen_q4 gen_asis_plain (the 4,800 old plain solutions are reused) · base_boxed -> gen_asis_base_boxed (all problems are new).
A --have dir must hold solutions of the same variant: gen_q4 counts as plain; any other dir must end in _<pv>.
Out: uid, problem, gold, pidx (0..n-1 in problem-list order; shard i of n = pidx % n == i). CPU only."""
import argparse, glob, json, os, sys
import pandas as pd
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from scripts.exp.paths import P

O = P["data"] + "/std3200/"
ab = lambda p: p if p.startswith("/") else O + p   # noqa: E731
ap = argparse.ArgumentParser()
ap.add_argument("--pv", required=True, choices=("plain", "base_boxed"))
ap.add_argument("--plist", default="dapo_asis.parquet"); ap.add_argument("--have", nargs="*", default=None)
ap.add_argument("--out", default="")
a = ap.parse_args()
have_dirs = a.have if a.have is not None else (["gen_q4", "gen_asis_plain"] if a.pv == "plain" else ["gen_asis_base_boxed"])
for d in have_dirs:
    ok = d.rstrip("/").endswith("_" + a.pv) or (a.pv == "plain" and d.rstrip("/").split("/")[-1] == "gen_q4")
    assert ok, f"--have {d}: not a {a.pv} solution dir (gen_q4 is plain; other dirs must end in _{a.pv})"
pl = pd.read_parquet(ab(a.plist))[["uid", "problem", "gold"]]
assert pl.uid.is_unique, "problem list uids must be unique"
have = set()
for d in have_dirs:
    for f in glob.glob(ab(d) + "/*.jsonl"):
        have |= {json.loads(x)["uid"] for x in open(f) if x.strip()}
rest = pl[~pl.uid.isin(have)].reset_index(drop=True)
rest["pidx"] = range(len(rest))
out = ab(a.out or f"pool_asis_{a.pv}.parquet")
if os.path.exists(out):
    old = pd.read_parquet(out)
    assert list(old.uid) == list(rest.uid) or set(old.uid) >= set(rest.uid), f"{out} exists with other problems — remove it or pick another --out"
    print(f"[a266-pool] {out} exists (kept; it already covers the {len(rest)} problems still without solutions)")
else:
    rest.to_parquet(out, index=False)
print(json.dumps({"pv": a.pv, "plist": ab(a.plist), "plist_rows": len(pl), "have_dirs": have_dirs, "have_solutions": len(have & set(pl.uid)),
                  "have_not_in_plist": len(have - set(pl.uid)), "rest": len(rest), "out": out}))
