"""a251 (12-06): mc_pfx_rot893_route.parquet = every stored first attempt of the pool on the baseline's 893 problems (INTENT C3-C5).
Problem set and each problem's draw share = baseline (controls stay valid). Inside a problem: share split 50:50 between wrong-first and
right-first rows when both kinds exist (else all to the one kind), uniform inside a kind. route_blind = a117 hedge flag.
Usage: python a251_data.py [--check]   (CPU, verl09 python)"""
import sys
sys.path.insert(0, "/home/ubuntu/seungpil/metacognition-math/scripts/launch")
import numpy as np, pandas as pd
from a247_data import D, POOL, BASE, hedged, arr, stats
from a249_data import kinds

OUT = D + "data/mc_pfx_rot893_route.parquet"


def main():
    P, B = pd.read_parquet(POOL), pd.read_parquet(BASE)
    totB = pd.Series(arr(B, "sample_weight").astype(float)).groupby(arr(B, "problem_uid")).sum()
    O = P[pd.Series(arr(P, "problem_uid"), index=P.index).isin(set(totB.index))].reset_index(drop=True)
    u, fw = arr(O, "problem_uid"), arr(O, "first_wrong").astype(bool)
    g = pd.DataFrame({"u": u, "fw": fw}); n = g.groupby(["u", "fw"]).size(); nk = g.groupby("u").fw.nunique()
    w = np.array([totB[a] / nk[a] / n[(a, b)] for a, b in zip(u, fw)])
    O["extra_info"] = [dict(e, sample_weight=float(x), route_blind=hedged(e["prefix"])) for e, x in zip(O.extra_info, w)]
    totO = pd.Series(w).groupby(u).sum(); d = (totO.reindex(totB.index) - totB).abs().max()
    assert set(totO.index) == set(totB.index) and d < 1e-9, d
    assert list(O.columns) == list(B.columns) and sorted(O.extra_info[0].keys()) == sorted(B.extra_info[0].keys())
    assert len(set(arr(O, "pfx_id"))) == len(O)
    for name, df in (("BASE", B), ("ROT893", O)):
        k, q = kinds(df)
        print(f"{name}: rows={len(df)} wrong={int(arr(df, 'first_wrong').astype(bool).sum())} eff_rows={1 / (q ** 2).sum():.0f} draws "
              + " ".join(f"{a}={b:.3f}" for a, b in k.items()))
    print(f"problems={len(totO)} both kinds={(nk == 2).sum()} max|share diff|={d:.1e}")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(D + "models/Qwen3-4B-Instruct-2507")
    m = stats("ROT893", O, tok); assert m <= 9000, m
    if "--check" not in sys.argv:
        O.to_parquet(OUT, index=False); print("wrote", OUT)


if __name__ == "__main__":
    main()
