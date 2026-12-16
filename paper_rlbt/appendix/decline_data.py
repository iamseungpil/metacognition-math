# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/decline_1105/decline_data.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""Why accuracy falls after step 20 (appendix). Per training step: share of rollouts cut at the training length cap and
mean rollout length, for all six RL methods (training logs). Per evaluated step: three-contest accuracy, test truncation,
accuracy of untruncated solutions, mean test tokens (eval texts.jsonl, graded with mc.grade). CPU only."""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import re, json, os, glob, statistics as st, sys
sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO))
from mc.grade import grade_answer
L = (_ROOT + "/scratch/logs/"); E = (_ROOT + "/scratch/eval/")
OUT = os.environ.get("RLBT_OUT", (_ROOT + "/scratch/analysis/u_checks_0925/decline_1105/decline.json"))
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
LOGS = {  # later files override earlier ones (resumed runs)
 "RLBT": ["mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0.5K32_tcblind_kl0_chi0.28_mb16_dapoHb0_r7168b32.log",
          "mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0.5K32l0.25_tcblind_kl0_chi0.28_mb16_dapoHb0d_r7168b32.log",
          "queue_rl_TdecayB0_s3_L40.log", "queue_rl_TdecayB0_s3_L100.log"],
 "GRPO_pfx": ["mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0K0_kl0_chi0.28_mb16_dapoHc0_r7168b32.log",
              "mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0K0l0.25_kl0_chi0.28_mb16_dapoHc0d_r7168b32.log",
              "queue_rl_Ctrl0_s3_L20.log", "queue_rl_Ctrl0_s3_L100.log"],
 "GRPO_full": ["pub_grpo_s3.log"], "RLSD": ["pub_rlsd_paper_s3.log"], "SDPO": ["pub_sdpo_ema_s3.log"], "RLRT": ["pub_rlrt_s3.log"]}
CAP = {"RLBT": 7168, "GRPO_pfx": 7168, "GRPO_full": 12288, "RLSD": 12288, "SDPO": 12288, "RLRT": 12288}
EVAL = {"RLBT": ("f_TdecayB0_s3_step", [10, 20, 40, 60, 80, 100]), "GRPO_pfx": ("f_Ctrl0_s3_step", [20, 40, 60, 80, 100]),
        "GRPO_full": ("f_pub_grpo_s3_step", [20, 40, 60, 100]), "RLSD": ("f_pub_rlsd_paper_s3_step", [20, 40, 60, 100]),
        "SDPO": ("f_pub_sdpo_ema_s3_step", [20, 40, 60, 100]), "RLRT": ("f_pub_rlrt_s3_step", [10, 20, 40, 60, 100])}
def num(k, s):
    m = re.search(re.escape(k) + r":\s*(?:np\.float64\()?([-0-9.eE+]+)", s); return float(m.group(1)) if m else None
out = {"_doc": __doc__, "cap": CAP, "train": {}, "test": {}}
for m, fs in LOGS.items():
    d = {}
    for f in fs:
        if not os.path.exists(L + f): continue
        for ln in open(L + f, errors="replace"):
            ln = ANSI.sub("", ln); s = re.search(r"\bstep:\s*(\d+)\s*-", ln)
            if not s: continue
            c, n = num("response_length/clip_ratio", ln), num("response_length/mean", ln)
            if c is not None: d[int(s.group(1))] = [c, n]
    out["train"][m] = [[k] + d[k] for k in sorted(d)]
def ev(run):
    R = []
    for b in ("aime24", "aime25", "hmmt25"):
        p = f"{E}{run}_{b}/texts.jsonl"
        if not os.path.exists(p): return None
        R += [json.loads(l) for l in open(p)]
    c = [bool(x.get("final_answer")) and bool(grade_answer(x["final_answer"], x["gold"])) for x in R]
    t = [bool(x.get("truncated")) for x in R]; u = [a for a, b in zip(c, t) if not b]
    return {"acc": sum(c) / len(c), "trunc": sum(t) / len(t), "untrunc_acc": sum(u) / len(u), "tok": st.mean(x["n_tok"] for x in R)}
out["test"]["base"] = [[0] + list(ev("rl_base").values())]
for m, (pre, steps) in EVAL.items():
    out["test"][m] = [[s] + list(r.values()) for s in steps for r in [ev(f"{pre}{s}")] if r]
out["test_cols"] = ["step", "acc", "trunc", "untrunc_acc", "tok"]; out["train_cols"] = ["step", "clip_ratio", "mean_len"]
json.dump(out, open(OUT, "w"), indent=1)
for m, v in out["train"].items():
    pk = max(v, key=lambda r: r[1]) if v else None
    print(m, "train steps", len(v), "peak clip", pk[:2] if pk else None, "step20", [r for r in v if r[0] == 20])
for m, v in out["test"].items(): print(m, [[r[0], round(r[1], 3), round(r[2], 3), round(r[3], 3), round(r[4] / 1e3, 1)] for r in v])
