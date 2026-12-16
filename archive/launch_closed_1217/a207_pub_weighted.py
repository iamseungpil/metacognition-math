"""a207 (11-11): public-baseline training set drawn with RLBT's problem distribution (user: every method on the same data).
RLBT samples first attempts by extra_info.sample_weight (mc_pfx_hedge_route, 1,190 rows / 893 problems); a problem's share = the sum of its rows'
weights. The baselines (pub_train_hedgeprobs, one row per problem) get the same shares by repetition: 3,200 rows = 100 steps x 32 problems,
row counts by largest remainder of 3,200 x share, shuffled once (seed 0), so one epoch = 100 steps with RLBT's expected problem frequencies.
Out: pub_train_hedgeprobs_w3200.parquet (+ .summary.json). CPU only, verl09 python."""
import collections, json
import numpy as np
import pandas as pd

D = "/hdd_data/seungpil/scratch/data/"
RLBT, PUB, OUT, N = D + "mc_pfx_hedge_route.parquet", D + "pub_train_hedgeprobs.parquet", D + "pub_train_hedgeprobs_w3200.parquet", 3200


def main():
    r = pd.read_parquet(RLBT)
    w = collections.Counter()
    for p, e in zip(r["problem"], r["extra_info"]):
        w[p.strip()] += float(dict(e)["sample_weight"])
    pub = pd.read_parquet(PUB)
    keys = [dict(e)["problem"].strip() for e in pub["extra_info"]]
    assert set(keys) == set(w), (len(set(keys) - set(w)), len(set(w) - set(keys)))
    share = np.array([w[k] for k in keys]) / sum(w.values())
    raw = share * N
    cnt = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - cnt))[: N - cnt.sum()]:
        cnt[i] += 1
    idx = np.repeat(np.arange(len(pub)), cnt)
    np.random.default_rng(0).shuffle(idx)
    out = pub.iloc[idx].reset_index(drop=True)
    out.to_parquet(OUT)
    s = np.sort(share)[::-1]
    summ = dict(rows=len(out), problems_used=int((cnt > 0).sum()), top64_share=round(float(s[:64].sum()), 3),
                effective_problems=round(float(1 / (share ** 2).sum()), 1), max_copies=int(cnt.max()), out=OUT)
    open(OUT.replace(".parquet", ".summary.json"), "w").write(json.dumps(summ, indent=1))
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
