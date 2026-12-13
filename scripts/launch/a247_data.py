"""a247 (12-05): two S1 data files, each one change from mc_pfx_hedge_route (baseline of rl_TdecayB0r). CPU only.
Lineage of the baseline: pool = mc_pfx_commit_dapo_screen_plain_long9000_route (a75_model2.weights maxp 9000 + a107 route) ->
a117_hedge_data: all 595 hedged rows + 595 non-hedged (seed 0, first_wrong stratified), route_blind := hedged; sample_weight inherited from the pool.
sample_weight (a75_model2.weights) = (N/2) * raw_i / sum_{rows of class(i)} raw, raw = eps + sqrt(p_succ (1 - p_succ)), class = first_wrong,
eps = .02 both classes (informative right rows 37 >= RIGHT_N 30), N and sums over the 5,757 pool rows (not re-normalised in the 1,190).
  W = mc_pfx_wide_route.parquet: every pool row (pool already = the validity filters), route_blind := a117 hedge flag, pool weights.
  P = mc_pfx_pair_route.parquet: problems with >= 1 wrong-first and >= 1 right-first row; per problem one wrong + one right row, each chosen by
      (0 < p_succ < 1 first, then highest p_succ, then lowest pfx_id); route_blind := hedge flag; sample_weight = the same formula on P's own
      rows (N = len(P), class sums over P -> wrong:right draws 50:50). Inheriting pool weights instead would give wrong draws .70 (baseline .53).
  For W the formula on its own rows == the pool weights (W = pool).
Usage: python a247_data.py [--check]  (--check = verify formula + print stats only, no write)"""
import re, sys
sys.path.insert(0, "/home/ubuntu/seungpil/metacognition-math")
import numpy as np, pandas as pd
from mc.grade import boxed_spans

D = "/hdd_data/seungpil/scratch/"
POOL, BASE = D + "data/mc_pfx_commit_dapo_screen_plain_long9000_route.parquet", D + "data/mc_pfx_hedge_route.parquet"
OUT_W, OUT_P = D + "data/mc_pfx_wide_route.parquet", D + "data/mc_pfx_pair_route.parquet"
HEDGE = re.compile(r"\b(perhaps|maybe|likely|probably|guess|i think|might be|not sure|unclear|seems|plausible|possibly)\b", re.I)  # = a117


def hedged(pre):
    sp = boxed_spans(pre)
    return bool(sp) and bool(HEDGE.search(pre[max(0, sp[-1][1] - 300):sp[-1][1]]))


def arr(df, k):
    return np.array([e[k] for e in df.extra_info])


def weights(fw, p, N, tot=None):
    raw = 0.02 + np.sqrt(p * (1 - p))
    tot = tot or {c: raw[fw == c].sum() for c in (True, False)}
    return np.array([(N / 2) * r / tot[bool(f)] for r, f in zip(raw, fw)]), tot


def with_route(df):
    ei = []
    for e in df.extra_info:
        e = dict(e); e["route_blind"] = hedged(e["prefix"]); ei.append(e)
    df = df.copy(); df["extra_info"] = ei
    return df


def stats(name, df, tok):
    fw, p, w = arr(df, "first_wrong").astype(bool), arr(df, "p_succ").astype(float), arr(df, "sample_weight").astype(float)
    q = w / w.sum(); mix = (p > 0) & (p < 1)
    L = np.array([len(tok.apply_chat_template([dict(x) for x in pr], add_generation_prompt=True, tokenize=True))
                  + len(tok.encode(e["prefix"], add_special_tokens=False)) for pr, e in zip(df.prompt, df.extra_info)])
    pc = np.percentile(L, [50, 90, 99]).astype(int)
    print(f"{name}: rows={len(df)} problems={len(set(arr(df, 'problem_uid')))} wrong={fw.sum()} right={(~fw).sum()} mixed_wrong={(fw & mix).sum()} "
          f"hedged={arr(df, 'route_blind').astype(bool).sum()} | draws: mixed_wrong={q[fw & mix].sum():.3f} never_fixed_wrong={q[fw & (p == 0)].sum():.3f} "
          f"other_wrong={q[fw & (p == 1)].sum():.3f} right={q[~fw].sum():.3f} | eff_rows={1 / (q ** 2).sum():.1f} | "
          f"tokens p50/p90/p99/max={pc[0]}/{pc[1]}/{pc[2]}/{L.max()}")
    return L.max()


def main():
    P, B = pd.read_parquet(POOL), pd.read_parquet(BASE)
    fwP, pP = arr(P, "first_wrong").astype(bool), arr(P, "p_succ").astype(float)
    wP, tot = weights(fwP, pP, len(P))
    assert abs(wP - arr(P, "sample_weight")).max() < 1e-6, "pool formula mismatch"
    wB, _ = weights(arr(B, "first_wrong").astype(bool), arr(B, "p_succ").astype(float), len(P), tot)
    dB = abs(wB - arr(B, "sample_weight")).max(); assert dB < 1e-6, dB
    assert (np.array([hedged(e["prefix"]) for e in B.extra_info]) == arr(B, "route_blind")).all(), "hedge flag mismatch"
    print(f"formula ok: baseline max|diff|={dB:.2e} (pool N={len(P)}, sum raw wrong={tot[True]:.4f} right={tot[False]:.4f}); baseline route_blind == a117 hedge flag")
    W = with_route(P)
    keep = []
    for uid, g in P.groupby(P.extra_info.map(lambda e: e["problem_uid"]), sort=True):
        f = g.extra_info.map(lambda e: bool(e["first_wrong"]))
        if f.all() or not f.any():
            continue
        for part in (g[f], g[~f]):
            ps = part.extra_info.map(lambda e: float(e["p_succ"])); pid = part.extra_info.map(lambda e: e["pfx_id"])
            key = pd.DataFrame({"m": ((ps > 0) & (ps < 1)).astype(int), "p": ps, "pid": pid}, index=part.index)
            keep.append(key.sort_values(["m", "p", "pid"], ascending=[False, False, True], kind="mergesort").index[0])
    PP = with_route(P.loc[sorted(keep)].reset_index(drop=True))
    fq, pq0 = arr(PP, "first_wrong").astype(bool), arr(PP, "sample_weight").astype(float)
    inh = pq0[fq].sum() / pq0.sum()
    wPP, _ = weights(fq, arr(PP, "p_succ").astype(float), len(PP))
    PP["extra_info"] = [dict(e, sample_weight=float(x)) for e, x in zip(PP.extra_info, wPP)]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(D + "models/Qwen3-4B-Instruct-2507")
    mB = stats("BASE", B, tok)
    for name, df, out in (("W", W, OUT_W), ("P", PP, OUT_P)):
        m = stats(name, df, tok); assert m <= 9000 and list(df.columns) == list(B.columns)
        assert sorted(df.extra_info[0].keys()) == sorted(B.extra_info[0].keys())
        if "--check" not in sys.argv:
            df.to_parquet(out, index=False)
            r = pd.read_parquet(out); assert len(r) == len(df) and np.allclose(arr(r, "sample_weight"), arr(df, "sample_weight"))
            print(f"  wrote {out}")
    print(f"note: baseline max tokens={mB}; P wrong draw share with inherited pool weights would be {inh:.3f} (written: self-normalised .500)")


if __name__ == "__main__":
    main()
