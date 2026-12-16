# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/best_step_1105/entropy_extract.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""Extract per-step actor/entropy from verl training logs (pub_* baselines) and merge fade.json curves. CPU only."""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import re, json, sys
L = (_ROOT + "/scratch/logs")
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
LOGS = {"GRPO (full solution)": "pub_grpo_s3.log", "RLSD": "pub_rlsd_paper_s3.log", "SDPO": "pub_sdpo_ema_s3.log"}
out, src = {}, {}
for m, f in LOGS.items():
    d = {}
    for ln in open(f"{L}/{f}", errors="replace"):
        ln = ANSI.sub("", ln)
        s = re.search(r"\bstep:\s*(\d+)\b", ln); e = re.search(r"actor/entropy:\s*(?:np\.float64\()?([-0-9.eE+]+)", ln)
        if s and e: d[int(s.group(1))] = float(e.group(1))
    out[m] = [[k, d[k]] for k in sorted(d)]; src[m] = f"{L}/{f}"
fade = json.load(open(sys.argv[1]))
for m, k in [("RLBT (ours)", "RLBT"), ("GRPO (first-attempt continuation)", "CTRL"), ("RLRT", "RLRT")]:
    out[m] = fade[k]["ent"]; src[m] = f"{sys.argv[1]} [{k}][ent]"
json.dump({"_doc": "per-step training actor/entropy; [[step, entropy], ...]. Sources in _src.", "_src": src, **out}, open(sys.argv[2], "w"), indent=1)
for m, v in out.items(): print(m, len(v), v[0] if v else None, v[-1] if v else None)
