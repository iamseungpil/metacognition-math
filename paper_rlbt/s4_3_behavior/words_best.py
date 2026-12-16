# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/best_step_1105/words_best.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""tab:words at best steps. 'paper' regexes = scratchpad words.py (source of the current tab:words numbers);
'caption' regexes = exactly the caption word lists. Per-solution mean over all 1,440 solutions, text after the first '\\boxed'. CPU only."""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import json, re, sys
E = (_ROOT + '/scratch/eval')
RX = {
 "paper": (r"\b(yes|correct|consistent|confirm(?:s|ed)?|matches|verified|indeed|so the answer is)\b",
           r"\b(wait|alternatively|recompute|recalculate|another (?:approach|way)|let me (?:re-?)?(?:compute|calculate|check|try)|actually|hmm|but is (?:this|that))\b"),
 "caption": (r"\b(yes|correct|consistent|confirm|matches|verified|indeed)\b",
             r"\b(wait|actually|hmm|alternatively|recompute|let me check|another approach)\b"),
}
RX = {k: (re.compile(a, re.I), re.compile(b, re.I)) for k, (a, b) in RX.items()}
runs = sys.argv[2:]; res = {"_doc": __doc__, "runs": {}}
for r in runs:
    o = {k: [0, 0] for k in RX}; n = 0; ta = 0.0
    for b in ['aime24', 'aime25', 'hmmt25']:
        for l in open(f'{E}/{r}_{b}/texts.jsonl'):
            d = json.loads(l); t = d.get('text') or ''; n += 1; i = t.find('\\boxed')
            if i < 0 or not t: continue
            post = t[i:]; ta += (1 - i / len(t)) * int(d.get('n_tok') or 0)
            for k, (C, X) in RX.items(): o[k][0] += len(C.findall(post)); o[k][1] += len(X.findall(post))
    res["runs"][r] = {"n": n, **{f"{k}_confirm_per_sol": o[k][0] / n for k in RX}, **{f"{k}_reopen_per_sol": o[k][1] / n for k in RX},
                      **{f"{k}_confirm_per1k_after": 1000 * o[k][0] / ta for k in RX}, **{f"{k}_reopen_per1k_after": 1000 * o[k][1] / ta for k in RX}}
    print(r, {k: round(v, 2) for k, v in res["runs"][r].items()}, flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)
