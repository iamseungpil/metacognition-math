"""a211 (11-11): a207_pub_weighted.py for the 1.7B / 8B problem sets. Baseline set = pm893_<MN>_pub_train (one row per problem) repeated by
largest remainder of 3,200 x (RLBT problem share = sum of extra_info.sample_weight of its rows in pm893_<MN>_B_train), shuffled seed 0.
Optional --maxp N (CTX_POLICY=cutprefix): first drop RLBT rows whose chat prompt (thinking template) is longer than N tokens, write
pm893_<MN>_B_train_maxp<N>.parquet, and take the shares from the kept rows (so both arms keep the same distribution).
usage: verl09 python a211_weighted.py MN [--maxp N] [--model PATH]   -> data/pm893/<MN>/pm893_<MN>_pub_train_w3200[_maxp<N>].parquet (+ .summary.json). CPU only."""
import argparse, collections, json
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("mn"); ap.add_argument("--maxp", type=int, default=0); ap.add_argument("--model", default="")
a = ap.parse_args()
D = f"/hdd_data/seungpil/scratch/data/pm893/{a.mn}/"; N = 3200; sfx = f"_maxp{a.maxp}" if a.maxp else ""
r = pd.read_parquet(D + f"pm893_{a.mn}_B_train.parquet")
if a.maxp:
    from transformers import AutoTokenizer
    M = a.model or {"q17k": "/hdd_data/seungpil/scratch/models/Qwen3-1.7B", "q8k": "/hdd_data/seungpil/scratch/models/Qwen3-8B"}[a.mn]
    tok = AutoTokenizer.from_pretrained(M)
    n = [len(tok.apply_chat_template(list(p), tokenize=True, add_generation_prompt=True, enable_thinking=True)) for p in r["prompt"]]
    keep = np.array(n) <= a.maxp
    print(f"[a211] maxp {a.maxp}: keep {keep.sum()}/{len(r)} rows")
    r = r[keep].reset_index(drop=True); r.to_parquet(D + f"pm893_{a.mn}_B_train{sfx}.parquet")
w = collections.Counter()
for p, e in zip(r["problem"], r["extra_info"]):
    w[p.strip()] += float(dict(e)["sample_weight"])
pub = pd.read_parquet(D + f"pm893_{a.mn}_pub_train.parquet")
keys = [dict(e)["problem"].strip() for e in pub["extra_info"]]
miss = set(w) - set(keys); assert not miss, f"{len(miss)} RLBT problems not in the pub set"
share = np.array([w.get(k, 0.0) for k in keys]); share = share / share.sum()
raw = share * N; cnt = np.floor(raw).astype(int)
for i in np.argsort(-(raw - cnt))[: N - cnt.sum()]:
    cnt[i] += 1
idx = np.repeat(np.arange(len(pub)), cnt); np.random.default_rng(0).shuffle(idx)
OUT = D + f"pm893_{a.mn}_pub_train_w3200{sfx}.parquet"; pub.iloc[idx].reset_index(drop=True).to_parquet(OUT)
s = np.sort(share)[::-1]
summ = dict(rows=int(len(idx)), problems_used=int((cnt > 0).sum()), top64_share=round(float(s[:64].sum()), 3),
            effective_problems=round(float(1 / (share ** 2).sum()), 1), max_copies=int(cnt.max()), out=OUT)
open(OUT.replace(".parquet", ".summary.json"), "w").write(json.dumps(summ, indent=1)); print(json.dumps(summ))
