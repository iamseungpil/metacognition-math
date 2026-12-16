# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a77_dapo.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""수정 70 RLRT 세팅 맞춤 — DAPO-Math-17k(로컬 캐시)에서 학습 문제 묶음(dapo_src_{h}.parquet, hc2_src 와 같은 칸)을 만든다.
179만 행 = 1.7만 문제 × 100 반복 → 문제 글 중복 제거 · DAPO 지시문(«Solve the following …», «Remember to put your answer …») 제거 ·
평가 문제(a53 FINAL·SCREEN·hdev·L5·MATH-500 등, 앞 80자 key)와 겹침 · 여러 문항(a56 `multi`) 제외 · 답 ≤ 40자 → 고정 씨앗 9,600 → 800 × 12."""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import json, random, re, sys
import os; sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a53_hard_dev import FINAL, SCREEN, key  # noqa: E402
from a56_hard_class import CH, D, NCH, multi  # noqa: E402

HEAD = re.compile(r"^Solve the following math problem step by step\..*?\n\n", re.S)
TAIL = re.compile(r"\s*Remember to put your answer on its own line after \"Answer:\"\.?\s*$")


def main():
    import ast
    import pandas as pd
    from datasets import load_dataset
    seen = set()
    for f in ("hdev_all.parquet", "math_eval_L5_800.parquet", "math_val_plain.parquet", *(SCREEN[k].split("/")[-1] for k in SCREEN)):
        d = pd.read_parquet(D + "data/" + f)
        seen |= {key(p) for p in (d["problem"] if "problem" in d else [e["problem"] for e in d["extra_info"]])}
    for hid, sp in FINAL + [("HuggingFaceH4/MATH-500", "test")]:
        seen |= {key(r["problem"]) for r in load_dataset(hid, split=sp)}
    ds = load_dataset("BytedTsinghua-SIA/DAPO-Math-17k", split="train")
    rows, got = [], set()
    for r in ds:
        msg = r["prompt"][0]["content"] if isinstance(r["prompt"], list) else ast.literal_eval(r["prompt"])[0]["content"]
        p = TAIL.sub("", HEAD.sub("", msg)).strip()
        g = str((r["reward_model"] or {}).get("ground_truth", "")).strip()
        k = key(p)
        if k in got or k in seen or multi(p) or not (0 < len(g) <= 40) or len(p) > 2500:
            continue
        got.add(k)
        rows.append({"data_source": "dapo", "prompt": [{"role": "user", "content": p}], "problem": p, "gold": g,
                     "reward_model": {"style": "rule", "ground_truth": g},
                     "extra_info": {"problem": p, "gold": g, "level": "", "subject": "dapo", "prompt_variant": "plain", "forced_redirect": 0}})
    pick = sorted(random.Random(20261012).sample(range(len(rows)), NCH * CH))
    for h in range(NCH):
        pd.DataFrame([rows[i] for i in pick[h::NCH]]).to_parquet(D + f"data/dapo_src_{h}.parquet")
    print(json.dumps({"unique_clean": len(rows), "excluded_eval_keys": len(seen), "picked": NCH * CH}))


if __name__ == "__main__":
    main()
