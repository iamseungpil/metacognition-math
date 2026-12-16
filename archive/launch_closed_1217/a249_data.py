"""a249 (12-05): mc_pfx_pair893_route.parquet = mc_pfx_hedge_route (1,190 rows / 893 problems) with the problem set and each problem's
draw share unchanged (controls RLRT/GRPO/... draw problems by the same share, a207_pub_weighted.py); only the attached first attempts change.
  Paired problem (has >= 1 wrong-first and >= 1 right-first row in the pool mc_pfx_commit_dapo_screen_plain_long9000_route): one wrong + one
  right row. A baseline row of that kind is kept (if the baseline holds several of one kind, the a247 rule picks among them); otherwise the
  pool row by (0 < p_succ < 1 first, then highest p_succ, then lowest pfx_id) -- the a247 rule, used for both kinds. The problem's baseline
  weight total is split 50:50 between the two rows.
  Unpaired problem (pool has only one kind): baseline rows and weights unchanged.
  route_blind = a117 hedge flag (a247_data.hedged) for new rows; kept rows keep theirs (== hedge flag, checked in a247_data.py).
Usage: python a249_data.py [--check]   (CPU, verl09 python; --check = stats only, no write)"""
import sys
sys.path.insert(0, "/home/ubuntu/seungpil/metacognition-math/scripts/launch")
import numpy as np, pandas as pd
from a247_data import D, POOL, BASE, hedged, arr, stats

OUT = D + "data/mc_pfx_pair893_route.parquet"


def pick(part):
    """a247 rule: 0<p<1 first, then highest p_succ, then lowest pfx_id."""
    ps = part.extra_info.map(lambda e: float(e["p_succ"])); pid = part.extra_info.map(lambda e: e["pfx_id"])
    key = pd.DataFrame({"m": ((ps > 0) & (ps < 1)).astype(int), "p": ps, "pid": pid}, index=part.index)
    return key.sort_values(["m", "p", "pid"], ascending=[False, False, True], kind="mergesort").index[0]


def kinds(df):
    fw, p, w = arr(df, "first_wrong").astype(bool), arr(df, "p_succ").astype(float), arr(df, "sample_weight").astype(float)
    q = w / w.sum()
    return dict(mixed_wrong=q[fw & (p > 0) & (p < 1)].sum(), never_fixed_wrong=q[fw & (p == 0)].sum(),
                other_wrong=q[fw & (p == 1)].sum(), right=q[~fw].sum()), q


def main():
    P, B = pd.read_parquet(POOL), pd.read_parquet(BASE)
    uidB, uidP = arr(B, "problem_uid"), arr(P, "problem_uid")
    totB = pd.Series(arr(B, "sample_weight").astype(float)).groupby(uidB).sum()
    fwP = pd.Series(arr(P, "first_wrong").astype(bool), index=P.index)
    paired = {u for u, g in fwP.groupby(uidP) if g.any() and not g.all()} & set(totB.index)
    rows, n_new = [], {True: 0, False: 0}
    for u in sorted(totB.index):
        gB = B[uidB == u]
        if u not in paired:
            rows += [dict(r) for _, r in gB.iterrows()]; continue
        fB = gB.extra_info.map(lambda e: bool(e["first_wrong"]))
        gP = P[uidP == u]; fP = gP.extra_info.map(lambda e: bool(e["first_wrong"]))
        for kind in (True, False):
            if (fB == kind).any():
                r = dict(B.loc[pick(gB[fB == kind])])
            else:
                r = dict(P.loc[pick(gP[fP == kind])]); n_new[kind] += 1
                r["extra_info"] = dict(r["extra_info"], route_blind=hedged(r["extra_info"]["prefix"]))
            r["extra_info"] = dict(r["extra_info"], sample_weight=float(totB[u] / 2))
            rows.append(r)
    O = pd.DataFrame(rows, columns=B.columns).reset_index(drop=True)
    totO = pd.Series(arr(O, "sample_weight").astype(float)).groupby(arr(O, "problem_uid")).sum()
    d = (totO.reindex(totB.index) - totB).abs().max()
    assert set(totO.index) == set(totB.index) and d < 1e-9, d
    assert list(O.columns) == list(B.columns) and sorted(O.extra_info[0].keys()) == sorted(B.extra_info[0].keys())
    assert len(set(arr(O, "pfx_id"))) == len(O)
    print(f"problems={len(totO)} paired={len(paired)} unpaired={len(totO) - len(paired)} max|share diff|={d:.1e} "
          f"new rows from pool: wrong={n_new[True]} right={n_new[False]}")
    for name, df, pr in (("BASE", B, None), ("PAIR893", O, None)):
        k, q = kinds(df); u = arr(df, "problem_uid")
        both = pd.Series(arr(df, "first_wrong").astype(bool)).groupby(u).agg(lambda s: s.any() and not s.all())
        qs = pd.Series(q).groupby(u).sum()
        print(f"{name}: draws " + " ".join(f"{a}={b:.3f}" for a, b in k.items()) + f" | share on problems with both kinds in file={qs[both].sum():.3f}")
    # unpaired problems: which kind the pool has
    fu = fwP.groupby(uidP).agg(lambda s: "wrong" if s.all() else ("right" if not s.any() else "both"))
    share = totB / totB.sum()
    for kind in ("right", "wrong"):
        us = [u for u in totB.index if u not in paired and fu[u] == kind]
        print(f"unpaired {kind}-only problems: {len(us)}  draw share={share[us].sum():.3f}")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(D + "models/Qwen3-4B-Instruct-2507")
    mB = stats("BASE", B, tok); mO = stats("PAIR893", O, tok)
    assert mO <= 9000, mO
    print(f"max prompt tokens: base={mB} pair893={mO} (MAX_PROMPT limit 9000)")
    if "--check" not in sys.argv:
        O.to_parquet(OUT, index=False)
        r = pd.read_parquet(OUT); assert len(r) == len(O) and np.allclose(arr(r, "sample_weight"), arr(O, "sample_weight"))
        print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
