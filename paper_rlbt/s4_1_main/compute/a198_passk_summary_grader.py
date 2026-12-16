# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a198_passk_summary_grader.py (2026-11-09); only path lines differ (tests/check_copies.py).
r"""a198 (11-09): unbiased pass@k (k=1..16) with the summary.json grader (mc.eval._acc = grade_math(text, gold)), so pass@1 equals the
accuracy in flops_exact.json / test_tokens.json (RLBT .5729). Replaces the mc.grade.grade_answer(final_answer, gold) version of passk_tok.json.
Same runs, same 90 problems x 16 samples, same x (mean n_tok). Run with the verl09 python. CPU only.
Out: paper/figures/data_1105/passk_tok.json"""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import json, sys
import os; sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO))
import numpy as np
from math import comb
from concurrent.futures import ProcessPoolExecutor
from mc.eval import _acc
E = (_ROOT + "/scratch/eval"); BM = ("aime24", "aime25", "hmmt25")
OUT = (_REPO + "/paper/figures/data_1105/passk_tok.json")
old = json.load(open(OUT)); new = {"_doc": old["_doc"].replace("mc.grade.grade_answer(final_answer, gold)", "mc.eval._acc = grade_math(text, gold), the summary.json grader (a198, 11-09)")}
for key, v in old.items():
    if key == "_doc": continue
    raw = []
    for b in BM:
        for ln in open(f"{E}/{v['dir']}_{b}/texts.jsonl"):
            r = json.loads(ln); raw.append((f"{b}:{r['problem_id']}", dict(text=r["text"], gold=str(r["gold"]), n_tok=int(r["n_tok"]))))
    with ProcessPoolExecutor(16) as ex: flags = list(ex.map(_acc, [x for _, x in raw], chunksize=32))
    P = {}
    for (p, x), f in zip(raw, flags): P.setdefault(p, []).append((bool(f), x["n_tok"]))
    ks = np.arange(1, 17); pk = []
    for k in ks:
        s = []
        for p, rows in P.items():
            n = len(rows); c = sum(r[0] for r in rows); s.append(1.0 - comb(n - c, k) / comb(n, k) if n - c >= k else 1.0)
        pk.append(float(np.mean(s)))
    tok = float(np.mean([np.mean([r[1] for r in rows]) for rows in P.values()]))
    new[key] = dict(dir=v["dir"], **{"pass": pk, "tok": tok}); print(key, round(pk[0], 4), 'old', round(v['pass'][0], 4), round(pk[-1], 4), round(v['pass'][-1], 4), round(tok), round(v['tok']))
json.dump(new, open(os.environ.get("RLBT_OUT", OUT), "w"), indent=1)
