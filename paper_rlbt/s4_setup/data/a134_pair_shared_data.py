# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a134_pair_shared_data.py (2026-11-09); only path lines differ (tests/check_copies.py).
r"""a134 (10-29): Pair-SFT data on the SHARED 893 problems (same recipe as a84 `pair`, only the row source is restricted).
Rows = data/mc_pfx_commit_dapo_screen_plain_long9000_route.parquet (the parquet behind mc_pfx_hedge_route, same pfx_id/j semantics as
the le6000 parquet used by a84) filtered to the problem_uids of data/mc_pfx_hedge_route.parquet (893). Everything else = a84_sft_data.pair_items
(wrong-first prefix + closing + BRIDGE + an independent correct, non-truncated pool solution; loss on the target only).
Budget: epochs over unique examples kept equal to a84 (3.51; a84 = 120 updates x 64 on 2,188 pairs) -> steps = round(epochs*N/bs).
usage: a134_pair_shared_data.py --seed 301 --out X.jsonl [--epochs 3.51 --bs 64 --max_len 17408]"""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import argparse, contextlib, io, json, sys
from pathlib import Path
import os; sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import a84_sft_data as A
D = A.D

def shared_uids() -> set:
    h = pd.read_parquet(D + "data/mc_pfx_hedge_route.parquet")
    u = {str(dict(e)["problem_uid"]) for e in h["extra_info"]}
    pub = D + "data/pub_train_hedgeprobs.parquet"
    if Path(pub).exists():                              # cross-check: same problem texts
        p = {str(x) for x in pd.read_parquet(pub)["extra_info"].map(lambda e: dict(e)["problem"])}
        assert p == {str(x) for x in h["problem"]}, "pub_train_hedgeprobs problems != hedge_route problems"
    return u

def gated_shared(tg: str) -> list[dict]:
    df = pd.read_parquet(D + "data/mc_pfx_commit_dapo_screen_plain_long9000_route.parquet")
    keep = shared_uids(); out = []
    for i, (q, e) in enumerate(zip(df["problem"], df["extra_info"])):
        e = dict(e)
        if str(e["problem_uid"]) not in keep: continue
        out.append({"pid": i, "problem": str(q), "gold": str(e.get("label") or e["gold"]), "pfx_id": str(e["pfx_id"]),
                    "uid": str(e["problem_uid"]), "prefix": str(e["prefix"]), "first_wrong": bool(e["first_wrong"])})
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=301)
    ap.add_argument("--epochs", type=float, default=3.51); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--max_len", type=int, default=17408); ap.add_argument("--steps", type=int, default=0)
    a = ap.parse_args()
    A.gated = gated_shared
    mk = lambda **k: argparse.Namespace(arm="pair", tg="dapo", plus=False, smoke=False, gen_dir=None, model=A.BASE, bs=a.bs,
                                        max_len=a.max_len, seed=a.seed, **k)
    steps = a.steps
    if not steps:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf): A.build(mk(steps=1, out=None))
        n = json.loads(buf.getvalue())["unique_examples"]; steps = max(1, round(a.epochs * n / a.bs))
    A.build(mk(steps=steps, out=a.out))
if __name__ == "__main__": main()
