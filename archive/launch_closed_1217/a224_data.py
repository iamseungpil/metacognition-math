r"""a224 (11-21): round-refresh data — round 2 of offline RLBT. Same 893 problems / row structure (659x1, 180x2, 45x3, 9x4) as
data/mc_pfx_hedge_route.parquet; first attempts written by the CURRENT policy (main run TdecayL30k100W20 s3 step 20). = a152_data.py rules
(mc.pool pfx_commit_records cut, `multi` rule, screen-round replacement, a75_model2 sample_weight formula, no hedge balancing) with:
  * P -> data/p893rd2/ (TG p893rd2), prompt+prefix limit MAXP 17000 (training MAX_PROMPT 17408, margin 408; a152: 9000),
  * first attempts k4 / 16384 tokens / seed 7 (a224_prep.sh), screening k8 / 16384 tokens / seed 11 (a224_screen.sh).
usage: a224_data.py setup | mid g | plan MODEL r | final MODEL     (final writes data/mc_pfx_round2_s3.parquet + .summary.json)"""
import json, os, shutil, sys
from collections import Counter
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import a152_data as A  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402

A.P = A.D + "data/p893rd2/"; TG = "p893rd2"; A.MAXP9 = MAXP = 17000
OUT = A.D + "data/mc_pfx_round2_s3.parquet"; INIT = A.D + "models/Qwen3-4B-Instruct-2507"


def setup():
    Path(A.P).mkdir(parents=True, exist_ok=True)
    for f in ["struct.json", "uids.parquet"] + [f"p893_src_{g}.parquet" for g in range(A.NG)]:
        if not Path(A.P + f).exists():
            shutil.copy(A.D + "data/p893/" + f, A.P + f)
    print(f"[a224] setup {A.P}: struct + p893_src_g copied from data/p893/")


def stats(df, tok):
    from mc import context as ctx
    ext = [dict(e) for e in df["extra_info"]]
    pl = [len(tok.encode(e["prefix"], add_special_tokens=False)) for e in ext]
    L = [len(tok.encode(ctx.turn1_prompt(tok, q, ctx.head_variant()) + e["prefix"], add_special_tokens=False)) for q, e in zip(df["problem"], ext)]
    return {"rows": len(df), "problems": len({e["problem_uid"] for e in ext}),
            "wrong_first_share": round(float(np.mean([bool(e["first_wrong"]) for e in ext])), 4),
            "prefix_tokens_median": float(np.median(pl)), "prefix_tokens_p90": float(np.quantile(pl, .9)),
            "prompt_plus_prefix_max": int(max(L)), "rows_per_problem": dict(Counter(Counter(e["problem_uid"] for e in ext).values()))}


def final(model):
    from transformers import AutoTokenizer
    A.final(TG, model, TG)
    src = A.P + f"{TG}_B_train.parquet"; shutil.copy(src, OUT)
    rep = json.load(open(A.P + f"{TG}_report.json"))
    pfx = {}
    for g in range(A.NG):
        s = json.load(open(A.P + f"{TG}_pfx_{g}.summary.json"))
        for k in ("n_rollouts", "n_no_box", "n_no_committed_box", "n_rows_without_veto", "n_rows"):
            pfx[k] = pfx.get(k, 0) + int(s.get(k) or 0)
    tok = AutoTokenizer.from_pretrained(model)
    summ = {"file": OUT, "policy": model, "box_judge": os.environ.get("BOXJ", INIT), "maxp": MAXP,
            "new": stats(pd.read_parquet(OUT), tok), "orig": stats(pd.read_parquet(A.REF), tok),
            "cut_rule_counts": pfx, "candidate_info": rep["candidate_info"],
            "shortfall": {k: rep[k] for k in ("short_problems", "short_rows", "problems_without_any_row")},
            "screen_rounds": rep["screen_rounds"], "informative_wrong": rep["informative_wrong"], "informative_right": rep["informative_right"],
            "cols_equal_orig": rep["cols_equal_4B"], "sw_sum_wrong": rep["sw_sum_wrong"], "sw_sum_right": rep["sw_sum_right"]}
    Path(OUT).with_suffix(".summary.json").write_text(json.dumps(summ, indent=1))
    print("[a224] SUMMARY " + json.dumps(summ))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "setup": setup()
    elif a[0] == "mid": A.mid(TG, int(a[1]))
    elif a[0] == "plan": print("NEW", A.plan(TG, a[1], int(a[2])))
    elif a[0] == "final": final(a[1])
