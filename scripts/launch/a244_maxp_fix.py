"""a244 (12-04): fixed --maxp filter for the thinking 1.7B / 8B RLBT data (= a211_weighted.py, one change).
Bug in a211_weighted.py: it measured len(chat_template(prompt)) only, but the RLBT row also carries extra_info.prefix (the stored first attempt,
up to ~24.5k tokens for 1.7B). So pm893_q17k_B_train_maxp20224.parquet = all 1,182 rows, and mc/trainer.py check_prompt_lengths (which counts
turn1_prompt + prefix, encoded separately, as the prefix agent loop does) refused 80 rows > 20,224 -> rc 1 at start (job pm893_q17k_r20k_B_s3, 11-18).
This file uses the trainer's own length (mc.context.turn1_prompt + prefix) and writes NEW files with suffix "_maxp<N>t" (old files untouched):
  data/pm893/<MN>/pm893_<MN>_B_train_maxp<N>t.parquet  and  pm893_<MN>_pub_train_w3200_maxp<N>t.parquet (+ .summary.json; shares from kept rows).
usage: MC_THINK=1 PROMPT_VARIANT=plain CUDA_VISIBLE_DEVICES= verl09 python a244_maxp_fix.py MN --maxp N   (CPU only)"""
import argparse, collections, json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/ubuntu/seungpil/metacognition-math")
assert os.environ.get("MC_THINK") == "1", "export MC_THINK=1"
from transformers import AutoTokenizer  # noqa: E402
from mc.context import turn1_prompt  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("mn"); ap.add_argument("--maxp", type=int, required=True)
a = ap.parse_args()
D = f"/hdd_data/seungpil/scratch/data/pm893/{a.mn}/"; N = 3200; sfx = f"_maxp{a.maxp}t"
M = {"q17k": "/hdd_data/seungpil/scratch/models/Qwen3-1.7B", "q8k": "/hdd_data/seungpil/scratch/models/Qwen3-8B"}[a.mn]
tok = AutoTokenizer.from_pretrained(M)
r = pd.read_parquet(D + f"pm893_{a.mn}_B_train.parquet")
pre = [str(dict(e).get("prefix") or "") for e in r["extra_info"]]
n = np.array([len(tok.encode(turn1_prompt(tok, str(q)), add_special_tokens=False)) + (len(tok.encode(p, add_special_tokens=False)) if p else 0)
              for q, p in zip(r["problem"], pre)])
keep = n <= a.maxp
fw = np.array([bool(dict(e).get("first_wrong")) for e in r["extra_info"]])
info = dict(rows=int(len(r)), kept=int(keep.sum()), dropped=int((~keep).sum()), max_len=int(n.max()),
            dropped_first_wrong=int((fw & ~keep).sum()), first_wrong_share_before=round(float(fw.mean()), 4), first_wrong_share_after=round(float(fw[keep].mean()), 4))
print("[a244] " + json.dumps(info))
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
summ = dict(filter=info, rows=int(len(idx)), problems_used=int((cnt > 0).sum()), top64_share=round(float(s[:64].sum()), 3),
            effective_problems=round(float(1 / (share ** 2).sum()), 1), max_copies=int(cnt.max()), out=OUT)
open(OUT.replace(".parquet", ".summary.json"), "w").write(json.dumps(summ, indent=1)); print(json.dumps(summ))
