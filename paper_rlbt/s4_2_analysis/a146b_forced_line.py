# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a146b_forced_line.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""a146b (11-07): forcing line of a budget-forced TRAINED baseline (a136 output), plus natural-end points.
Fixes two faults of a146 when run as `A146_CTRL=f_bforce_pub_... python3 a146_lencontrol.py`:
  (1) the system python3 has no math_verify; mc.grade.grade_answer raised ImportError, a146.ok() swallowed it -> every row wrong (acc 0.0);
  (2) the forcing line was only built `if CTRL in data`, i.e. when the control run was also named in A146_RUNS -> no 'forcing_line' key.
Here grading is checked before any work (exit 2 if it does not work), and the forcing line is built from the control run directly.
Same definitions as a146: answer(k) = last \\boxed before the k-th forced wait, tokens(k) = position of the k-th wait (k = 0: n_tok_first).
Sanity: k = 0 accuracy vs the unforced eval of the same checkpoint (eval/<base>_<bench>/summary.json 'acc').
usage (verl09 env, it has math_verify):
  A146_CTRL=f_bforce_pub_rlrt_s3_step60 A146_OUT=best_step_1105/data_lencontrol_forced_rlrt.json /hdd_data/seungpil/envs/verl09/bin/python a146b_forced_line.py"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("A146_OUT", "/dev/null")          # a146 reads env at import; its OUT is unused here
import numpy as np
import a146_lencontrol as A
from mc.grade import grade_answer

CTRL = os.environ["A146_CTRL"]
OUT = os.environ["A146_OUT"]
RUNS = os.environ.get("A146B_RUNS", "f_TdecayB0_s3_step20 f_pub_grpo_s3_step100 f_pub_rlrt_s3_step60").split()
BASE = CTRL.replace("f_bforce_", "f_", 1)                 # unforced eval of the same checkpoint


def check_grader():
    try:
        assert grade_answer("204", "204") and not grade_answer("205", "204")
    except Exception as e:  # noqa: BLE001
        sys.exit(f"[a146b] grader does not work in {sys.executable}: {e!r}  (use <env_verl>/bin/python)")


def main():
    check_grader()
    for b in A.BENCH:
        if not os.path.exists(f"{A.E}/{CTRL}_{b}/texts.jsonl"):
            sys.exit(f"[a146b] missing {CTRL}_{b}/texts.jsonl")
    fp, Mf = A.forced_matrix(A.load_forced(CTRL))
    xf = Mf[:, :, 1].mean(0); acc = Mf[:, :, 0].mean(0); yf = np.maximum.accumulate(acc)
    res = {"control": CTRL, "base": BASE, "runs": {}, "missing": [],
           "forcing_line": dict(k=list(range(Mf.shape[1])), tok=[float(v) for v in xf], acc=[float(v) for v in acc], acc_envelope=[float(v) for v in yf])}
    # sanity: k = 0 vs the unforced eval (row-weighted over the three contests, like the pooled mean over problems: 16 rows each)
    sm = [json.load(open(f"{A.E}/{BASE}_{b}/summary.json")) for b in A.BENCH]
    fs = [json.load(open(f"{A.E}/{CTRL}_{b}/summary.json")) for b in A.BENCH]
    res["sanity"] = dict(k0_acc=float(acc[0]), k0_tok=float(xf[0]),
                         base_eval_acc=float(np.average([s["acc"] for s in sm], weights=[s["rows"] for s in sm])),
                         base_eval_tok=float(np.average([s["tok_per_row"] for s in sm], weights=[s["rows"] for s in sm])),
                         forced_summary_first_acc=float(np.average([s.get("first_acc", np.nan) for s in fs], weights=[s["rows"] for s in fs])),
                         k20_acc=float(acc[-1]), forced_summary_acc=float(np.average([s["acc"] for s in fs], weights=[s["rows"] for s in fs])))
    rng = np.random.default_rng(0); B = 2000
    for r in RUNS:
        P = A.load(r)
        if P is None:
            res["missing"].append(r); continue
        pids, M = A.per_problem_caps(P)
        x = M[:, -1, 1].mean(); y = M[:, -1, 0].mean(); yl = A.interp(xf, yf, x)
        ent = dict(tok=float(x), acc=float(y), line_acc=yl)
        if pids == fp and yl is not None:
            d = []
            for _ in range(B):
                ix = rng.integers(0, len(fp), len(fp))
                lb = A.interp(Mf[ix][:, :, 1].mean(0), np.maximum.accumulate(Mf[ix][:, :, 0].mean(0)), M[ix, -1, 1].mean())
                if lb is not None:
                    d.append(M[ix, -1, 0].mean() - lb)
            ent.update(above_line=float(y - yl), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)), n_boot=len(d))
        res["runs"][r] = dict(vs_forcing_line=ent)
    json.dump(res, open(OUT, "w"), indent=1)
    print("wrote", OUT, "missing", res["missing"])
    print("sanity", {k: round(v, 4) for k, v in res["sanity"].items()})
    print("forcing line k:tok:acc:env", [(k, round(t), round(a_, 3), round(e, 3)) for k, t, a_, e in zip(res["forcing_line"]["k"], xf, acc, yf)][::2])
    for r, v in res["runs"].items():
        e = v["vs_forcing_line"]
        print("%-26s tok %6.0f acc %.3f line %s above %s [%s,%s]" % (r, e["tok"], e["acc"], e["line_acc"], e.get("above_line"), e.get("lo"), e.get("hi")))


if __name__ == "__main__":
    main()
