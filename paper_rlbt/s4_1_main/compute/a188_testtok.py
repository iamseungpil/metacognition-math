# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a188_testtok.py (2026-11-09); only path lines differ (tests/check_copies.py).
r"""a188 (11-07, item 5b): accuracy at equal TEST tokens. CPU only; run with the verl09 python (math_verify for mc.grade).
Rows = each method's 16 test solutions per problem at its validation-chosen step (eval/<run>_{aime24,aime25,hmmt25}/texts.jsonl; 90 problems).
  pass@1  : mean over problems of (mean correctness of the 16; correctness = mc.grade.grade_math(text, gold), the summary.json grader), x = mean over problems of the mean n_tok per solution.
  maj@k   : k = 1..16 solutions drawn without replacement (S = 200 draws per problem, seed 0; k = 16 = all); answer = the most frequent final answer
            (final_answer, whitespace / \left \right / \dfrac normalised; ties broken at random); correct = mc.grade(answer, gold);
            x = mean over problems of the expected total n_tok of the k solutions.
  RLBT cut: RLBT's solutions cut at a token cap and scored with the LAST \boxed that ends before the cap (no box before the cap = wrong), as a146b,
            but box positions come from the tokenizer's offsets (exact) instead of a146's char-fraction estimate. Two caps per other method m:
            'equal_mean' = the cap at which RLBT's mean min(n_tok, cap) equals m's mean n_tok (bisection), 'cap_at_mean' = cap = m's mean n_tok.
CIs: bootstrap over problems (2,000, seed 0). Sanity: pass@1 recomputed here vs summary.json 'acc' (printed; must match to 1e-9).
usage: a188_testtok.py -> paper/figures/data_1105/test_tokens.json"""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import json, os, re, sys
from collections import Counter
sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO))
import numpy as np
from mc.grade import boxed_spans, grade_answer

E = (_ROOT + "/scratch/eval"); BM = ("aime24", "aime25", "hmmt25")
OUT = (_REPO + "/paper/figures/data_1105/test_tokens.json")
RUNS = {"base": "rl_base", "RLBT": "f_TdecayB0_s3_step20", "RLRT": "f_pub_rlrt_s3_step60", "GRPO first-attempt": "f_Ctrl0_s3_step100",
        "GRPO full": "f_pub_grpo_s3_step100", "RLSD": "f_pub_rlsd_paper_s3_step100", "SDPO": "f_pub_sdpo_ema_s3_step20", "Pair-SFT": "f_pairshr_s3_step92",
        "teacher sees first attempt": "f_TdecayS0_s3_step20"}
S, B = 200, 2000
_gc = {}


def ok(a, g):
    if not a:
        return False
    if (a, g) not in _gc:
        _gc[(a, g)] = bool(grade_answer(a, g))
    return _gc[(a, g)]


def norm(a):
    a = re.sub(r"\\left|\\right|\s+", "", a or "").replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").rstrip(".")
    return a


def load(run):
    from concurrent.futures import ProcessPoolExecutor
    from mc.eval import _acc                                       # = summary.json grading (grade_math(text, gold)), 16 processes as mc.eval
    raw = []
    for b in BM:
        for ln in open(f"{E}/{run}_{b}/texts.jsonl"):
            r = json.loads(ln); raw.append((f"{b}:{r['problem_id']}", dict(n=int(r["n_tok"]), a=r.get("final_answer") or "", g=str(r["gold"]), text=r["text"], gold=str(r["gold"]))))
    with ProcessPoolExecutor(16) as ex:
        flags = list(ex.map(_acc, [x for _, x in raw], chunksize=32))
    P = {}
    for (p, x), f in zip(raw, flags):
        x["c"] = bool(f); P.setdefault(p, []).append(x)
    return P


def boot(x, seed=0):
    x = np.asarray(x, float); bs = x[np.random.default_rng(seed).integers(0, len(x), (B, len(x)))].mean(1)
    return dict(mean=float(x.mean()), lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)), n=int(len(x)))


def maj(P, k, rng):
    """per problem: (expected maj@k correctness, expected tokens of k solutions)"""
    acc, tok = [], []
    for p in sorted(P):
        rows = P[p]; n = len(rows); draws = 1 if k == n else S; a_, t_ = 0.0, 0.0
        for _ in range(draws):
            ix = rng.permutation(n)[:k]
            cnt = Counter(norm(rows[i]["a"]) for i in ix if rows[i]["a"]); t_ += sum(rows[i]["n"] for i in ix)
            if cnt:
                top = max(cnt.values()); cand = sorted(x for x, v in cnt.items() if v == top); pick = cand[rng.integers(len(cand))]
                a_ += any(rows[i]["c"] for i in ix if norm(rows[i]["a"]) == pick)           # the picked answer string is graded (same string -> same grade)
        acc.append(a_ / draws); tok.append(t_ / draws)
    return acc, tok


def cut_scores(P, tok):
    """RLBT rows -> (n_tok, [(token index where the box ends, correct)]) using tokenizer offsets (exact)."""
    out = {}
    for p, rows in P.items():
        L = []
        for r in rows:
            enc = tok(r["text"], add_special_tokens=False, return_offsets_mapping=True); ends = [e for _, e in enc["offset_mapping"]]
            import bisect
            bx = [(bisect.bisect_left(ends, s[2]) + 1, ok(s[0], r["g"])) for s in boxed_spans(r["text"])]   # tokens needed to finish the box
            L.append((r["n"], len(enc["input_ids"]), bx))
        out[p] = L
    return out


def at_cap(C, cap):
    acc, tok = [], []
    for p in sorted(C):
        a, t = [], []
        for n, nt, bx in C[p]:
            before = [c for e, c in bx if e <= cap]
            a.append(bool(before and before[-1])); t.append(min(n, cap))
        acc.append(np.mean(a)); tok.append(np.mean(t))
    return acc, tok


def main():
    try:
        assert grade_answer("204", "204") and not grade_answer("205", "204")
    except Exception as e:  # noqa: BLE001
        sys.exit(f"grader does not work: {e!r} (use the verl09 python)")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained((_ROOT + "/scratch/models/Qwen3-4B-Instruct-2507"))
    D = {lab: load(r) for lab, r in RUNS.items()}
    res = dict(spec=__doc__, runs=RUNS, methods={})
    for lab, P in D.items():
        assert len(P) == 90 and all(len(v) == 16 for v in P.values()), (lab, len(P))
        summ = np.mean([json.load(open(f"{E}/{RUNS[lab]}_{b}/summary.json"))["acc"] for b in BM])
        p1 = [np.mean([r["c"] for r in P[p]]) for p in sorted(P)]; t1 = [np.mean([r["n"] for r in P[p]]) for p in sorted(P)]
        print(f"{lab:28s} pass@1 {np.mean(p1):.4f} (summary {summ:.4f}) mean tokens {np.mean(t1):8.0f}", flush=True)
        assert abs(np.mean(p1) - summ) < 1e-9, (lab, np.mean(p1), summ)
        rng = np.random.default_rng(0); mk = []
        for k in range(1, 17):
            a, t = maj(P, k, rng); mk.append(dict(k=k, acc=boot(a), tokens_per_problem=float(np.mean(t))))
        res["methods"][lab] = dict(run=RUNS[lab], pass1=boot(p1), tokens_per_solution=float(np.mean(t1)), summary_acc=float(summ), maj=mk)
    C = cut_scores(D["RLBT"], tok)
    full = at_cap(C, 10 ** 9)
    res["rlbt_cut_check"] = dict(acc_no_cap_last_box=float(np.mean(full[0])), pass1=res["methods"]["RLBT"]["pass1"]["mean"],
                                 note="no-cap last-box accuracy vs final_answer pass@1 (should be equal up to rows whose final_answer is not the last box)")
    cuts = {}
    nt = np.array([n for p in C for n, _, _ in C[p]])
    for lab, m in res["methods"].items():
        if lab == "RLBT":
            continue
        T = m["tokens_per_solution"]; lo, hi = 1.0, float(nt.max())
        if np.minimum(nt, hi).mean() <= T:
            capq = None
        else:
            for _ in range(60):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if np.minimum(nt, mid).mean() < T else (lo, mid)
            capq = hi
        e = {}
        for name, cap in (("equal_mean", capq), ("cap_at_mean", T)):
            if cap is None:
                e[name] = dict(cap=None, note="RLBT's mean tokens are already below this method's mean"); continue
            a, t = at_cap(C, cap); e[name] = dict(cap=float(cap), acc=boot(a), mean_tokens=float(np.mean(t)))
        e["method_acc"] = m["pass1"]; e["method_tokens"] = T
        cuts[lab] = e
        print(f"RLBT cut to {lab:28s} T={T:7.0f}: equal-mean cap {e['equal_mean'].get('cap') or 0:7.0f} acc {e['equal_mean'].get('acc', {}).get('mean', float('nan')):.4f} "
              f"| cap=T acc {e['cap_at_mean']['acc']['mean']:.4f} | {lab} {m['pass1']['mean']:.4f}", flush=True)
    res["rlbt_cut_to_other_mean_tokens"] = cuts
    print("no-cap last-box check", res["rlbt_cut_check"])
    json.dump(res, open(os.environ.get("RLBT_OUT", OUT), "w"), indent=1)


if __name__ == "__main__":
    main()
