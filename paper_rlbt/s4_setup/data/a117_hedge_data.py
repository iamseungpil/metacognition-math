# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a117_hedge_data.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""a117 (10-26): 헷지 라우팅 데이터 — 앞부분이 «불확실한 첫 답»으로 끝나는 행(첫 답=앞부분의 마지막 \\boxed, train_hook 규약) 앞 300자에 헷지어가 있으면 route_blind=True.
출력 = 헷지 행 전부 + 같은 수의 비헷지 행(seed 0, first_wrong 층화로 원래 틀림 비율 유지). 나머지 열은 그대로. CPU 전용."""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import re, sys
import os; sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO))
import numpy as np, pandas as pd
from mc.grade import boxed_spans
D = (_ROOT + "/scratch/")
SRC, OUT = D + "data/mc_pfx_commit_dapo_screen_plain_long9000_route.parquet", os.environ.get("RLBT_OUT", D + "data/mc_pfx_hedge_route.parquet")
HEDGE = re.compile(r"\b(perhaps|maybe|likely|probably|guess|i think|might be|not sure|unclear|seems|plausible|possibly)\b", re.I)
df = pd.read_parquet(SRC)
def hedged(pre):
    sp = boxed_spans(pre)
    return bool(sp) and bool(HEDGE.search(pre[max(0, sp[-1][1] - 300):sp[-1][1]]))
h = np.array([hedged(e["prefix"]) for e in df.extra_info]); fw = np.array([bool(e["first_wrong"]) for e in df.extra_info])
print(f"total={len(df)} hedged={h.sum()} (W={(h & fw).sum()} R={(h & ~fw).sum()}) nonhedged={(~h).sum()} (W={(~h & fw).sum()} R={(~h & ~fw).sum()})")
rng = np.random.default_rng(0); keep = list(np.where(h)[0])
nh = int(h.sum()); nw = round(nh * (~h & fw).sum() / (~h).sum())   # 층화: 비헷지 풀의 틀림 비율 유지(= 원래 비율)
for w, need in ((True, nw), (False, nh - nw)):
    pool = np.where(~h & (fw == w))[0]
    keep += list(rng.choice(pool, size=need, replace=False))
keep = sorted(keep); out = df.iloc[keep].reset_index(drop=True).copy()
hh = h[keep]; ei = []
for e, b in zip(out.extra_info, hh):
    e = dict(e); e["route_blind"] = bool(b); ei.append(e)
out["extra_info"] = ei
out.to_parquet(OUT)
o = pd.read_parquet(OUT); oh = np.array([e["route_blind"] for e in o.extra_info]); ow = np.array([bool(e["first_wrong"]) for e in o.extra_info])
print(f"out={len(o)} blind={oh.sum()} (W={(oh & ow).sum()} R={(oh & ~ow).sum()}) nonblind={(~oh).sum()} (W={(~oh & ow).sum()} R={(~oh & ~ow).sum()}) wrong_share={ow.mean():.3f} (orig {fw.mean():.3f})")
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(D + "models/Qwen3-4B-Instruct-2507")
m = 0
for p, e in zip(o.prompt, o.extra_info):
    n = len(tok.apply_chat_template([dict(x) for x in p], add_generation_prompt=True, tokenize=True)) + len(tok.encode(e["prefix"], add_special_tokens=False)); m = max(m, n)
print("max prompt+prefix tokens:", m, "<=9000:", m <= 9000)
