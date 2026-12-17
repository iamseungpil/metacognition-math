"""Learning curves from the one-set evaluation summaries (12-12). Reads <eval>/f[4][bb]_<NAME>_step<s>_<set>/summary.json and writes
one CSV (arm, k, step, per-set accuracy, 5-set mean, sets found) and one PNG (5-set mean against the step, one line per arm).
usage: /hdd_data/seungpil/envs/pbanana/bin/python curve.py OUT_PREFIX LABEL=NAME [LABEL=NAME ...] [--bb] [--k 4|16] [--base I4base_init_step0]
  NAME = the evaluation name without _step<s>, e.g. pub_W200_rlrt_s3 or W_rlbt_s3. NAME+20 = the run started from a step-20 model (v3: pub_W2s_grpo_s3+20). --bb = public-prompt dirs (f4bb_/fbb_).
  Step 0 = the untrained model (--base, 16 samples only). A step is drawn only when all 5 sets exist; the CSV shows partial steps too."""
import argparse, glob, json, os, re
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("arms", nargs="+"); ap.add_argument("--bb", action="store_true")
ap.add_argument("--k", type=int, default=4); ap.add_argument("--base", default="I4base_init_step0"); a = ap.parse_args()
ROOTS = [os.environ["RLBT_EVAL"], os.environ["RLBT_KEEP"] + "/reference_eval"]; SETS = ["aime24", "aime25", "aime26", "hmmt25", "hmmt26"]; bb = "bb" if a.bb else ""
def acc(tag, name):
    out = {}
    for s in SETS:
        f = next((f for f in (f"{r}/{tag}_{name}_{s}/summary.json" for r in ROOTS) if os.path.exists(f)), None)
        if f:
            out[s] = json.load(open(f))["acc"]
    return out
rows = []; base = acc("f" + bb, a.base)
for arm in a.arms:
    lab, name = arm.split("=", 1); name, _, off = name.partition("+"); tag = ("f4" if a.k == 4 else "f") + bb
    steps = sorted({int(m.group(1)) for root in ROOTS for d in glob.glob(f"{root}/{tag}_{name}_step*_*") if (m := re.search(r"_step(\d+)_[a-z0-9]+$", d))})
    for st, r in [(0, base)] + [(s, acc(tag, f"{name}_step{s}")) for s in steps]:
        if r:
            rows.append(dict(arm=lab, k=16 if st == 0 else a.k, step=st + int(off or 0) * (st > 0), **{s: r.get(s) for s in SETS}, mean5=sum(r.values()) / len(r), n_sets=len(r)))
import pandas as pd
df = pd.DataFrame(rows, columns=["arm", "k", "step"] + SETS + ["mean5", "n_sets"]); df.to_csv(a.out + ".csv", index=False); print(df.round(4).to_string(index=False))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6, 3.6))
for lab, g in df[df.n_sets == 5].groupby("arm", sort=False):
    ax.plot(g.step, g.mean5, marker="o", ms=3, label=lab)
ax.set_xlabel("training step"); ax.set_ylabel(f"5-set accuracy (avg@{a.k})"); ax.legend(frameon=False); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(a.out + ".png", dpi=200)
