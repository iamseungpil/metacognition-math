r"""a198b (11-09): fill the evaluated steps that decline.json lacked (GRPO first-attempt continuation 40/60/80/100, RLBT 100, ...) with the same
row definition as data_decline_1105.py (grade_answer(final_answer, gold); columns step, acc, trunc, untrunc_acc, tok). Existing rows are kept.
Run with the verl09 python. Writes paper/figures/data_1105/decline.json."""
import json, os, statistics as st, sys
sys.path.insert(0, "/home/ubuntu/seungpil/metacognition-math")
from mc.grade import grade_answer
E = "/hdd_data/seungpil/scratch/eval/"; P = "/home/ubuntu/seungpil/metacognition-math/paper/figures/data_1105/decline.json"
EVAL = {"RLBT": ("f_TdecayB0_s3_step", [10, 20, 40, 60, 80, 100]), "GRPO_pfx": ("f_Ctrl0_s3_step", [20, 40, 60, 80, 100]),
        "GRPO_full": ("f_pub_grpo_s3_step", [20, 40, 60, 100]), "RLSD": ("f_pub_rlsd_paper_s3_step", [20, 40, 60, 100]),
        "SDPO": ("f_pub_sdpo_ema_s3_step", [20, 40, 60, 100]), "RLRT": ("f_pub_rlrt_s3_step", [10, 20, 40, 60, 100])}
def ev(run):
    R = []
    for b in ("aime24", "aime25", "hmmt25"):
        p = f"{E}{run}_{b}/texts.jsonl"
        if not os.path.exists(p): return None
        R += [json.loads(l) for l in open(p)]
    c = [bool(x.get("final_answer")) and bool(grade_answer(x["final_answer"], x["gold"])) for x in R]
    t = [bool(x.get("truncated")) for x in R]; u = [a for a, b in zip(c, t) if not b]
    return {"acc": sum(c) / len(c), "trunc": sum(t) / len(t), "untrunc_acc": sum(u) / len(u), "tok": st.mean(x["n_tok"] for x in R)}
D = json.load(open(P))
for m, (pre, steps) in EVAL.items():
    have = {r[0] for r in D["test"][m]}
    for s in steps:
        if s in have: continue
        r = ev(f"{pre}{s}")
        if r: D["test"][m].append([s] + list(r.values())); print("added", m, s, {k: round(v, 3) for k, v in r.items()})
    D["test"][m].sort(key=lambda r: r[0])
json.dump(D, open(P, "w"), indent=1)
