# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a189_preH.py (2026-11-09); only path lines differ (tests/check_copies.py).
r"""a189 (11-07, item 5c): entropy change BEFORE the first answer, on the SAME text for every model (the base model's test solutions).
Input = eval/a132_pmi/<run>__on_rl_base.npz (a132 with A132_TEXTS=rl_base): pre_dH = H_run - H_base at each of the (<= 1,024) tokens before the first
\boxed (context = prompt(problem) + first attempt so far; identical ids for every run), pre_off = offset from the first \boxed, pre_pid = problem.
Rows are recovered in order (a row = a run of increasing pre_off); their first answers are graded against gold by repeating a132.rows_of's filter
(same texts, same order: <= 4 rows per problem, a first \boxed, >= 50 window tokens; pre only when >= 50 tokens precede the box) - the row count and
token count must match the npz exactly (asserted).
Reported per method: mean pre_dH (per problem mean over its tokens, then mean over problems, bootstrap 95% CI over problems, 2,000, seed 0), by first answer
wrong / right, by 128-token bins of the offset (-1024..-1), and the window dH after the first answer (a132 dH, same rows) for contrast.
usage: a189_preH.py -> paper/figures/data_1105/pre_answer_entropy.json   (CPU; verl09 python)"""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO))
import numpy as np
import a132_pmi_map as A
from mc.grade import boxed_spans, grade_answer

RUNS = {"RLBT": "f_TdecayB0_s3_step20", "RLRT": "f_pub_rlrt_s3_step60", "GRPO first-attempt": "f_Ctrl0_s3_step100", "GRPO full": "f_pub_grpo_s3_step100",
        "teacher sees first attempt": "f_TdecayS0_s3_step20"}
OUT = (_REPO + "/paper/figures/data_1105/pre_answer_entropy.json")


def row_groups(tok, per=4, win=2048, min_win=50):
    """(pid, group, npre) per a132 row, same filter and order as a132.rows_of on rl_base."""
    out, cnt = [], {}
    for a in A.answers("rl_base"):
        sp = boxed_spans(a["text"])
        if not sp or cnt.get(a["pid"], 0) >= per:
            continue
        a0 = sp[0][2]; end = sp[-1][2] if len(sp) > 1 else len(a["text"])
        if len(tok(a["text"][a0:end], add_special_tokens=False)["input_ids"][:win]) < min_win:
            continue
        cnt[a["pid"]] = cnt.get(a["pid"], 0) + 1
        npre = len(tok(a["text"][:sp[0][1]], add_special_tokens=False)["input_ids"][-8192:])
        out.append((a["pid"], "right" if grade_answer(sp[0][0], a["gold"]) else "wrong", npre))
    return out


def boot(x, B=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return dict(mean=None, lo=None, hi=None, n=0)
    bs = x[np.random.default_rng(seed).integers(0, len(x), (B, len(x)))].mean(1)
    return dict(mean=float(x.mean()), lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)), n=int(len(x)))


def per_problem(pid, v, mask=None):
    m = np.ones(len(v), bool) if mask is None else mask
    ps = sorted(set(pid[m])); return [float(v[m & (pid == p)].mean()) for p in ps]


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(A.BASE)
    rg = row_groups(tok); pre_rows = [r for r in rg if r[2] >= 50]
    res = dict(spec=__doc__, runs=RUNS, n_rows=len(rg), n_rows_with_pre=len(pre_rows), methods={})
    for lab, run in RUNS.items():
        z = np.load(f"{A.E}/a132_pmi/{run}__on_rl_base.npz")
        off, dH, pid = z["pre_off"].astype(int), z["pre_dH"], z["pre_pid"]
        starts = np.r_[0, np.where(np.diff(off) <= 0)[0] + 1]; lens = np.diff(np.r_[starts, len(off)])
        assert len(starts) == len(pre_rows) and all(int(l) == min(r[2], A.PRE_N) for l, r in zip(lens, pre_rows)), (lab, len(starts), len(pre_rows))
        assert all(pid[s] == r[0] for s, r in zip(starts, pre_rows))
        grp = np.repeat([r[1] for r in pre_rows], lens)
        e = dict(n_tokens=int(len(dH)), pre_dH=boot(per_problem(pid, dH)))
        for g in ("wrong", "right"):
            e[f"pre_dH_{g}_first"] = boot(per_problem(pid, dH, grp == g))
        e["pre_dH_by_offset_bin"] = [dict(bin=[-1024 + 128 * i, -1024 + 128 * (i + 1) - 1], **boot(per_problem(pid, dH, (off >= -1024 + 128 * i) & (off < -1024 + 128 * (i + 1)))))
                                     for i in range(8)]
        wpid, wdH = z["pid"], z["dH"]
        e["post_window_dH"] = boot(per_problem(wpid, wdH))
        res["methods"][lab] = e
        print(f"{lab:28s} pre dH {e['pre_dH']['mean']:+.4f} [{e['pre_dH']['lo']:+.4f},{e['pre_dH']['hi']:+.4f}] wrong {e['pre_dH_wrong_first']['mean']:+.4f} "
              f"right {e['pre_dH_right_first']['mean']:+.4f} | last bin {e['pre_dH_by_offset_bin'][-1]['mean']:+.4f} | post-answer window dH {e['post_window_dH']['mean']:+.4f}", flush=True)
    json.dump(res, open(os.environ.get("RLBT_OUT", OUT), "w"), indent=1)


if __name__ == "__main__":
    main()
