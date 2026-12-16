# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a146_lencontrol.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""a146 (11-01): length control. Accuracy as a function of tokens, within one run (difficulty is held fixed).
For a token cap L, a row is scored with the last \\boxed answer that ends before token L (no box before L = wrong); tokens used = min(n_tok, L).
Box token position = (character position / text length) x n_tok (texts carry no per-token offsets, so this is an estimate).
Two lines:  (1) the TRUNCATION curve of a run (cap curve above; a run that thinks longer is hurt by a low cap, so it is only a bound);
(2) the FORCING line: the budget-forced base text (f_bforce_base, 20 forced "Wait, let me re-check" at most) read after k forced waits, k = 0..20:
tokens(k) = position of the k-th wait (k = 0: the base's own end n_tok_first), answer(k) = last box before that wait. B / others at their natural end
are compared with this line at the SAME mean tokens (upper envelope of the line = running max, linear interpolation; 90-problem bootstrap). CPU only.  env A146_RUNS (space separated), A146_OUT.
usage: a146_lencontrol.py  -> paper/figures/data_lencontrol_1101.json"""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import sys, json, os, bisect
sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO))
import numpy as np
from mc.grade import grade_answer, boxed_spans

E = (_ROOT + "/scratch/eval")
BENCH = ["aime24", "aime25", "hmmt25"]
RUNS = os.environ.get("A146_RUNS", "rl_base f_bforce_base f_TdecayB_s3_step20 f_TdecayB_s3_step40 f_hedgeC_s3_step40 f_pub_grpo_s3_step20 f_pub_rlsd_paper_s3_step20").split()
OUT = os.environ.get("A146_OUT", (_REPO + "/paper/figures/data_lencontrol_1101.json"))
CAPS = [2000, 4000, 6000, 8000, 10000, 12000, 16000, 20000, 24000, 32000, 38912]
CTRL = os.environ.get("A146_CTRL", "f_bforce_base")   # forced control run; a trained baseline after 11-06
_gc = {}


def ok(a, g):
    if not a:
        return False
    if (a, g) not in _gc:
        try:
            _gc[(a, g)] = bool(grade_answer(a, g))
        except Exception:
            _gc[(a, g)] = False
    return _gc[(a, g)]


def load(run):
    P = {}   # pid -> list of (n_tok, [(pos_tok, correct)...])
    for b in BENCH:
        p = f"{E}/{run}_{b}/texts.jsonl"
        if not os.path.exists(p):
            return None
        for ln in open(p):
            r = json.loads(ln)
            t, g, n = r["text"], str(r["gold"]), r["n_tok"]
            boxes = [(s[2] / max(len(t), 1) * n, ok(s[0], g)) for s in boxed_spans(t)]   # s = (answer, start, end)
            P.setdefault(f"{b}:{r['problem_id']}", []).append((n, boxes))
    return P


WAIT = "\n\nWait, let me re-check my work carefully."


def load_forced(run=CTRL):
    """pid -> list of (n_tok, [pos_tok of k-th wait], boxes)  for the forcing line"""
    P = {}
    for b in BENCH:
        for ln in open(f"{E}/{run}_{b}/texts.jsonl"):
            r = json.loads(ln); t, g, n = r["text"], str(r["gold"]), r["n_tok"]
            ws, i = [], t.find(WAIT)
            while i >= 0:
                ws.append(i); i = t.find(WAIT, i + 1)
            n1 = r.get("n_tok_first", n)
            ptok = [n1 + (c - ws[0]) / max(len(t) - ws[0], 1) * (n - n1) for c in ws]
            boxes = [(s[2], ok(s[0], g)) for s in boxed_spans(t)]          # char end of box, correct
            P.setdefault(f"{b}:{r['problem_id']}", []).append((n, n1, ws, ptok, boxes))
    return P


def forced_matrix(P, K=21):
    """pids, array [n_problem, K, 2] = mean over rows of (correct after k waits, tokens used after k waits)"""
    pids = sorted(P); M = np.zeros((len(pids), K, 2))
    for i, p in enumerate(pids):
        for n, n1, ws, ptok, boxes in P[p]:
            for k in range(K):
                if k < len(ws):
                    cut, tok = ws[k], (n1 if k == 0 else ptok[k])
                else:
                    cut, tok = 10 ** 12, n
                before = [c for e, c in boxes if e <= cut]
                M[i, k, 0] += bool(before and before[-1]); M[i, k, 1] += tok
        M[i] /= len(P[p])
    return pids, M


def per_problem_caps(P):
    """pids, matrix [n_problem, n_cap, 2] = mean over the problem's rows of (correct@cap, tokens used)"""
    pids = sorted(P); M = np.zeros((len(pids), len(CAPS), 2))
    for i, p in enumerate(pids):
        for n, boxes in P[p]:
            for j, L in enumerate(CAPS):
                before = [c for pos, c in boxes if pos <= L]
                M[i, j, 0] += bool(before and before[-1]); M[i, j, 1] += min(n, L)
        M[i] /= len(P[p])
    return pids, M


def bins(P, edges=(0, 4000, 8000, 12000, 16000, 24000, 32000, 1e9)):
    out = []
    rows = [(n, boxes[-1][1] if boxes else False) for rs in P.values() for n, boxes in rs]
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = [c for n, c in rows if lo <= n < hi]
        out.append(dict(lo=lo, hi=hi if hi < 1e8 else None, share=len(s) / len(rows), acc=float(np.mean(s)) if s else None, n=len(s)))
    return out


def interp(xs, ys, x):
    """linear interpolation of the control cap-curve at mean tokens x (xs ascending); None outside the range"""
    if x > xs[-1] + 1e-9:        # left of the line: flat at the base value (the line never decreases)
        return None
    return float(np.interp(x, xs, ys))


def main():
    data, missing = {}, []
    for r in RUNS:
        P = load(r)
        if P is None:
            missing.append(r); continue
        data[r] = per_problem_caps(P) + (bins(P),)
    res = {"caps": CAPS, "runs": {}, "missing": missing, "control": CTRL}
    for r, (pids, M, bn) in data.items():
        res["runs"][r] = dict(acc_at_cap=[float(a) for a in M[:, :, 0].mean(0)], tok_at_cap=[float(a) for a in M[:, :, 1].mean(0)], bins=bn)
    if CTRL in data:
        fp, Mf = forced_matrix(load_forced())
        xf = Mf[:, :, 1].mean(0); yf = np.maximum.accumulate(Mf[:, :, 0].mean(0))
        res["forcing_line"] = dict(k=list(range(Mf.shape[1])), tok=[float(v) for v in xf], acc=[float(v) for v in Mf[:, :, 0].mean(0)], acc_envelope=[float(v) for v in yf])
        rng = np.random.default_rng(0); B = 2000
        for r, (pids, M, _) in data.items():
            if pids != fp:
                continue
            x = M[:, -1, 1].mean(); y = M[:, -1, 0].mean(); yl = interp(xf, yf, x)
            ent = dict(tok=float(x), acc=float(y), line_acc=yl)
            if yl is not None:
                d = []
                for _ in range(B):
                    ix = rng.integers(0, len(fp), len(fp))
                    lb = interp(Mf[ix][:, :, 1].mean(0), np.maximum.accumulate(Mf[ix][:, :, 0].mean(0)), M[ix, -1, 1].mean())
                    if lb is not None:
                        d.append(M[ix, -1, 0].mean() - lb)
                ent.update(above_line=float(y - yl), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)), n_boot=len(d))
            res["runs"][r]["vs_forcing_line"] = ent
    json.dump(res, open(OUT, "w"), indent=1)
    print("wrote", OUT, "missing", missing)
    if "forcing_line" in res:
        print("forcing line k:tok:acc", [(k, round(t), round(a_, 3)) for k, t, a_ in zip(res["forcing_line"]["k"], res["forcing_line"]["tok"], res["forcing_line"]["acc"])][::2])
    for r, v in res["runs"].items():
        e = v.get("vs_forcing_line", {})
        print("%-30s tok %6.0f acc %.3f line %s above %s [%s,%s]" % (r, e.get("tok", 0), e.get("acc", 0), e.get("line_acc"), e.get("above_line"), e.get("lo"), e.get("hi")))


if __name__ == "__main__":
    main()
