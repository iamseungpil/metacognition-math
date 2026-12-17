#!/usr/bin/env python
"""Equal-step table of the 200-step arms (public prompt, seed 3): 5-set mean by step. v3 starts from a step-20 model, so its steps are shifted by 20.
usage: python scripts/exp/eqstep.py            (prints 4-sample and 16-sample tables; a step with fewer than 5 sets is shown as n/5)
Step 0 = the untrained model (16 samples, .4533). Reads eval/<prefix><NAME>_step<s>_<set>/summary.json (field acc).
Second table per sample count: mean answer length in tokens (field tok_per_row) - report it with every accuracy (12-13: RLBT answers are longer)."""
import collections, glob, json, os, re
ROOTS = [os.environ["RLBT_KEEP"] + "/reference_eval", os.environ["RLBT_EVAL"]]   # source scripts/exp/paths.sh first; our own evaluation wins
ARMS = {"RLBT": "W_rlbt_s3", "RLRT": "pub_W200_rlrt_s3", "RLSD": "pub_W200_rlsd_paper_s3", "GRPO": "pub_W200_grpo_s3",
        "SDPO": "pub_W200_sdpo_s3", "OPSD": "pub_W200_opsd_s3", "v2": "Wmix_rlbt_s3", "v3": "pub_W2s_grpo_s3"}
SHIFT = {"v3": 20}
def table(pre, key="acc"):
    t = collections.defaultdict(dict)
    for lab, name in ARMS.items():
        st = collections.defaultdict(dict)
        for d in [d for root in ROOTS for d in glob.glob(f"{root}/{pre}{name}_step*_*")]:
            m = re.match(rf".*{re.escape(pre + name)}_step(\d+)_(\w+)$", d); f = os.path.join(d, "summary.json")
            if m and os.path.exists(f): st[int(m.group(1)) + SHIFT.get(lab, 0)][m.group(2)] = json.load(open(f))[key]
        for s, v in st.items(): t[s][lab] = (f"{sum(v.values()) / 5:.3f}" if key == "acc" else f"{sum(v.values()) / 5 / 1000:.1f}k") if len(v) == 5 else f"{len(v)}/5"
    return t
for k, pre in (("4 samples", "f4bb_"), ("16 samples", "fbb_")):
    t = table(pre); print(f"== {k} (step 0 = .453)"); print("step | " + " | ".join(ARMS))
    for s in sorted(t): print(f"{s:>4} | " + " | ".join(f"{t[s].get(a, '-'):>5}" for a in ARMS))
    t = table(pre, "tok_per_row"); print(f"-- {k}: mean answer length (tokens)")
    for s in sorted(t): print(f"{s:>4} | " + " | ".join(f"{t[s].get(a, '-'):>5}" for a in ARMS))
