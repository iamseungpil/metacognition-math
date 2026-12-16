# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a197_budget_regrade.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""a197 (11-09): is the post-step-20 decline only a length change? Re-grade existing contest texts cut at equal token budgets.
Each solution is cut to its first B tokens (Qwen3-4B-Instruct tokenizer); the cut text is graded with mc.grade.grade_math (no box -> wrong).
If step 20 is not above later steps at the same budget, the decline is a test-length effect; if it stays above, ability was lost. CPU only.
Out: paper/figures/data_1105/budget_regrade.json
"""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import json, os, signal, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = os.environ.get("RLBT_REPO", _REPO)
sys.path.insert(0, REPO)
from mc.grade import grade_math

E = Path((_ROOT + "/scratch/eval"))
TOK = (_ROOT + "/scratch/models/Qwen3-4B-Instruct-2507")
BENCH = ("aime24", "aime25", "hmmt25")
BUDGETS = (8192, 12288, 16384, 20480, None)   # None = full text
RUNS = {"RLBT": ("TdecayB0_s3", (10, 20, 40, 60, 80, 100)), "RLBT_rev": ("TdecayB0rv_s3", (20, 40)),
        "GRPO_pfx": ("Ctrl0_s3", (20, 40, 60, 100)), "GRPO_full": ("pub_grpo_s3", (20, 40, 60, 100)),
        "RLRT": ("pub_rlrt_s3", (10, 20, 40, 60, 100))}
OUT = Path(REPO) / "paper/figures/data_1105/budget_regrade.json"


def _alarm(*_):
    raise TimeoutError


def _grade(a):
    t, g = a
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(20)
    try:
        return bool(grade_math(t, str(g)))
    except BaseException:
        return False
    finally:
        signal.alarm(0)


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOK)
    pool = ProcessPoolExecutor(32)
    res = {}
    for name, (run, steps) in RUNS.items():
        for s in steps:
            rows = []
            for b in BENCH:
                f = E / f"f_{run}_step{s}_{b}" / "texts.jsonl"
                if not f.exists():
                    rows = None
                    break
                rows += [json.loads(l) for l in open(f)]
            if not rows:
                print("skip", name, s, flush=True)
                continue
            ids = tok([r["text"] for r in rows], add_special_tokens=False)["input_ids"]
            o = {"n": len(rows), "mean_tokens": sum(map(len, ids)) / len(ids)}
            for B in BUDGETS:
                texts = [r["text"] if B is None or len(x) <= B else tok.decode(x[:B]) for r, x in zip(rows, ids)]
                ok = list(pool.map(_grade, [(t, r["gold"]) for t, r in zip(texts, rows)], chunksize=8))
                o[str(B or "full")] = sum(ok) / len(ok)
            res.setdefault(name, {})[s] = o
            print(name, s, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items()}, flush=True)
            json.dump({"_doc": __doc__, "budgets": [str(b or "full") for b in BUDGETS], "results": res}, open(os.environ.get("RLBT_OUT", OUT), "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
