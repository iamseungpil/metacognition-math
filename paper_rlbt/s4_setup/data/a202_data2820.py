# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a202_data2820.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""a202 (11-09): broad-data training set for RLBT / GRPO (first-attempt continuation) at the same batch and steps.
Source = the DAPO first attempts already cut (dapo17_pfx_{0..11}: 8,095 rows / 2,820 problems whose 4 base answers disagreed).
One first attempt per problem (seed 0), prompt + prefix <= MAXP tokens, no overlap with tests / dev set
(normalized-text key equal, or 13-char shingle Jaccard >= .5). Uniform sampling (sample_weight 1.0 for every row).
Out: /hdd_data/seungpil/scratch/data/mc_pfx_dapo2820.parquet (+ .summary.json). Run with the verl09 python. CPU only."""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import glob, json, random, re, sys
import os; sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO))
import pandas as pd
from datasets import load_dataset
from transformers import AutoTokenizer
from mc import context as ctx

D = (_ROOT + "/scratch/")
OUT = os.environ.get("RLBT_OUT", D + "data/mc_pfx_dapo2820.parquet")
MAXP = 9000
TESTS = [("HuggingFaceH4/aime_2024", "train"), ("math-ai/aime25", "test"), ("MathArena/hmmt_feb_2025", "train"),
         ("MathArena/aime_2026", "train"), ("MathArena/hmmt_feb_2026", "train"), ("HuggingFaceH4/MATH-500", "test")]


def norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def sh(s, n=13):
    s = norm(s)
    return {s[i:i + n] for i in range(max(1, len(s) - n + 1))}


def main():
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(D + "data/dapo17_pfx_*.parquet"), key=lambda x: int(re.findall(r"_(\d+)\.parquet", x)[0]))], ignore_index=True)
    ref = []
    for hid, sp in TESTS:
        d = load_dataset(hid, split=sp)
        col = "problem" if "problem" in d.column_names else "question"
        ref += [(hid, p) for p in d[col]]
    for f in ("hdev_all.parquet", "math_val_plain.parquet"):
        d = pd.read_parquet(D + "data/" + f)
        ref += [(f, p) for p in (d["problem"] if "problem" in d else [e["problem"] for e in d["extra_info"]])]
    rkeys = {norm(p) for _, p in ref}
    rsh = [sh(p) for _, p in ref]
    tok = AutoTokenizer.from_pretrained(D + "models/Qwen3-4B-Instruct-2507")
    hv = ctx.head_variant()
    ext = [dict(e) for e in df["extra_info"]]
    by = {}
    for i, e in enumerate(ext):
        by.setdefault(e["problem_uid"], []).append(i)
    rnd = random.Random(0)
    keep, drop = [], {"overlap_key": 0, "overlap_jacc": 0, "too_long": 0}
    maxj = 0.0
    for uid in sorted(by):
        q = df["problem"][by[uid][0]]
        if norm(q) in rkeys:
            drop["overlap_key"] += 1; continue
        s = sh(q); j = max(len(s & r) / max(1, len(s | r)) for r in rsh)
        if j >= .5:
            drop["overlap_jacc"] += 1; continue
        maxj = max(maxj, j)
        cand = [i for i in by[uid] if len(tok.encode(ctx.turn1_prompt(tok, q, hv) + ext[i]["prefix"], add_special_tokens=False)) <= MAXP]
        if not cand:
            drop["too_long"] += 1; continue
        keep.append(rnd.choice(cand))
    for i in keep:
        ext[i].update(sample_weight=1.0, weight=1.0, src="dapo2820", route_blind=True, p_succ=-1.0)
    out = df.iloc[keep].copy()
    out["extra_info"] = [ext[i] for i in keep]
    out = out.reset_index(drop=True)
    out.to_parquet(OUT)
    fw = [ext[i]["first_wrong"] for i in keep]
    summ = dict(src_rows=len(df), src_problems=len(by), rows=len(out), first_wrong=sum(map(bool, fw)), dropped=drop,
                max_jaccard_kept=round(maxj, 3), maxp=MAXP, n_ref=len(ref), out=OUT)
    open(OUT.replace(".parquet", ".summary.json"), "w").write(json.dumps(summ, indent=1))
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
