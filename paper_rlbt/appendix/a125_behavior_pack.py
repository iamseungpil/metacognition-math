# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a125_behavior_pack.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""a125 (10-28): Section 4.3 behaviour pack - one JSON with every behaviour number of the test answers (AIME24/25, HMMT25, avg@16).
Per run: accuracy, pass@k (k 1..16), distinct final answers per problem, and on difficulty-matched buckets (base model's
per-problem accuracy: hard <.25, mid .25-.75, easy >=.75) first-answer accuracy, fix of wrong first answers, break of right ones,
hedge vs fixability, checking language, anchoring (restating the first answer X) and "jump" revisions (new answer after <400 chars
of work - the copying check for gold-teacher variants). Rows are cached per run in eval/a125_cache/<run>.json.
usage: python a125_behavior_pack.py [--out paper/figures/data_behavior.json] [GROUP=run1,run2 ...]   (default groups below)"""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import comb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO))
import a121_revision_why as W  # noqa: E402
from mc.grade import boxed_spans, grade_answer, revision_zone  # noqa: E402

BENCH = ("aime24", "aime25", "hmmt25")
CACHE = f"{W.E}/a125_cache"
JUMP = 400
GROUPS = {"base": ["rl_base"], "grpo": ["f_hedgeC_s3_step20", "f_hedgeC_s5_step20"], "grpo_pfx": ["rl_pfx_r6144b32_s3", "rl_pfx_r6144b32_s5"],
          "reset": ["rl_reset_r6144b32_s3", "rl_reset_r6144b32_s5"], "pair_sft": ["rl_sft_pair_s3", "rl_sft_pair_s5"],
          "opsd": ["rl_opsd_r6144b32_s3"], "rlsd": ["rl_rlsd_r12288b32_s3"], "ours": ["f_TdecayB_s3_step20"], "ours_route": ["f_Tdecay_s3_step20", "f_TdecayX_s5_step20"],
          "ours_gold": ["f_TdecayE_s3_step20"], "ours_blind_gold": ["f_TdecayEB_s3_step20"]}


def row(r):
    t = str(r.get("text") or ""); g = str(r.get("gold") or ""); sp = boxed_spans(t); b = t.find("\\boxed")
    if not sp or b < 0:                                   # no answer at all (mostly truncated): wrong, no first answer
        return dict(pid=r["pid"], ok=False, fc=None)
    z = revision_zone(t) or {"first_answer": sp[0][0], "last_answer": sp[0][0], "revised": False}   # one box: no revision
    X = str(z["first_answer"]).strip(); fc = bool(grade_answer(X, g)); rev = bool(z["revised"])
    lc = bool(grade_answer(z["last_answer"], g)) if rev else fc
    after = t[b + 7 + len(X):]
    work = t.rfind("\\boxed") - (b + 7 + len(X)) if rev else None
    return dict(pid=r["pid"], ok=lc, fc=fc, rev=rev, ans=str(z["last_answer"] if rev else X).strip().replace(" ", ""),
                hedge=bool(W.HEDGE.search(t[max(0, b - 300):b])), check=bool(W.CHECK.search(after)),
                restate=len(X) >= 1 and X in after[:3000], work=work)


def load(run):
    p = f"{CACHE}/{run}.json"
    if os.path.exists(p):
        return json.load(open(p))
    rows = []
    for bn in BENCH:
        f = f"{W.E}/{run}_{bn}/texts.jsonl"
        if not os.path.exists(f):
            return None
        for ln in open(f):
            r = json.loads(ln); r["pid"] = f"{bn}:{r.get('problem_id') or r.get('group_id')}"; rows.append(r)
    with ProcessPoolExecutor(16) as ex:
        out = list(ex.map(row, rows, chunksize=32))
    os.makedirs(CACHE, exist_ok=True); json.dump(out, open(p, "w"))
    return out


def rate(xs, p):
    return [round(sum(map(p, xs)) / len(xs), 4), len(xs)] if xs else [None, 0]


def summarize(R, bucket):
    per = defaultdict(list)
    for x in R:
        per[x["pid"]].append(x)
    n = min(len(v) for v in per.values())
    passk = [round(sum(1 - comb(len(v) - sum(x["ok"] for x in v), k) / comb(len(v), k) for v in per.values()) / len(per), 4) for k in range(1, n + 1)]
    out = {"acc": {bn: rate([x for x in R if x["pid"].startswith(bn)], lambda x: x["ok"]) for bn in BENCH},
           "acc_mean": round(sum(rate([x for x in R if x["pid"].startswith(bn)], lambda x: x["ok"])[0] for bn in BENCH) / 3, 4),
           "passk": passk, "distinct": round(sum(len({x.get("ans") for x in v}) for v in per.values()) / len(per), 3)}
    for bk in ("all", "hard", "mid", "easy"):
        S = [x for x in R if x["fc"] is not None and (bk == "all" or bucket(x["pid"]) == bk)]
        Wr = [x for x in S if not x["fc"]]; Rr = [x for x in S if x["fc"]]; C = [x for x in Wr if x["check"]]
        J = [x for x in S if x["rev"] and x["work"] is not None]
        out[bk] = {"first_acc": rate(S, lambda x: x["fc"]), "final_acc": rate(S, lambda x: x["ok"]), "rev|W": rate(Wr, lambda x: x["rev"]),
                   "fix|W": rate(Wr, lambda x: x["ok"]), "rev|R": rate(Rr, lambda x: x["rev"]), "break|R": rate(Rr, lambda x: not x["ok"]),
                   "hedge|W": rate(Wr, lambda x: x["hedge"]), "hedge|R": rate(Rr, lambda x: x["hedge"]),
                   "fix|W,hedge": rate([x for x in Wr if x["hedge"]], lambda x: x["ok"]), "fix|W,nohedge": rate([x for x in Wr if not x["hedge"]], lambda x: x["ok"]),
                   "check|W": rate(Wr, lambda x: x["check"]), "restate|W,check": rate(C, lambda x: x["restate"]),
                   "rev|W,check,restate": rate([x for x in C if x["restate"]], lambda x: x["rev"]),
                   "rev|W,check,norestate": rate([x for x in C if not x["restate"]], lambda x: x["rev"]),
                   "jump|rev": rate(J, lambda x: x["work"] < JUMP), "fixprec|rev,W": rate([x for x in J if not x["fc"]], lambda x: x["ok"])}
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out_path = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else (_REPO + "/paper/figures/data_behavior.json")
    groups = dict(GROUPS, **{a.split("=")[0]: a.split("=")[1].split(",") for a in args if "=" in a})
    base = load("rl_base"); acc = defaultdict(list)
    for x in base:
        acc[x["pid"]].append(x["ok"])
    diff = {p: sum(v) / len(v) for p, v in acc.items()}
    bucket = lambda p: "hard" if diff[p] < .25 else "mid" if diff[p] < .75 else "easy"
    res = {"_doc": __doc__.split("\n")[0], "_buckets": {k: sum(bucket(p) == k for p in diff) for k in ("hard", "mid", "easy")}, "_jump_chars": JUMP}
    for g, runs in groups.items():
        got = {r: load(r) for r in runs}
        got = {r: v for r, v in got.items() if v}
        if not got:
            print(f"[a125] {g}: no eval yet", flush=True); continue
        res[g] = {"runs": list(got), "pooled": summarize([x for v in got.values() for x in v], bucket),
                  "per_run": {r: summarize(v, bucket) for r, v in got.items()}}
        m = res[g]["pooled"]["mid"]
        print(f"[a125] {g:16s} acc {res[g]['pooled']['acc_mean']:.3f} | mid first {m['first_acc'][0]:.2f} fix {m['fix|W'][0]:.3f} break {m['break|R'][0]:.3f} "
              f"| jump {res[g]['pooled']['all']['jump|rev'][0]} distinct {res[g]['pooled']['distinct']} pass@16 {res[g]['pooled']['passk'][-1]}", flush=True)
    json.dump(res, open(out_path, "w"), indent=1)
    print(f"[a125] wrote {out_path}")


if __name__ == "__main__":
    main()
