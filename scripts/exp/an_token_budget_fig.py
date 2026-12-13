"""Figure: 5-set accuracy against the answer-token budget, from the table that an_token_budget.py writes (cut_table.tsv).
usage: /hdd_data/seungpil/envs/pbanana/bin/python scripts/exp/an_token_budget_fig.py OUT.png PREFIX LABEL [LABEL ..] [--step N] [--dir DIR] [--title T]
  PREFIX = fbb_ (16 samples) or f4bb_ (4 samples); LABEL = the labels given to an_token_budget.py (the newest row of a label is drawn).
  --step N = only rows of that training step (and step 0 = the untrained model).
  A label without a method colour (for example "untrained") is drawn grey and dashed."""
import argparse, csv
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

B = [4096, 8192, 12288, 16384, 20480, 26624, 38912]
COL = {"RLBT": "#257de0", "RLRT": "#f47230", "RLSD": "#00b894", "GRPO": "#f2a600", "SDPO": "#ee7fac", "OPSD": "#008a17"}   # same colour per method in every figure
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("prefix"); ap.add_argument("labels", nargs="+")
ap.add_argument("--dir", default="/hdd_data/seungpil/scratch/analysis/token_budget_1213"); ap.add_argument("--title", default=""); ap.add_argument("--step", default=""); a = ap.parse_args()
rows = {}
for r in csv.reader(open(a.dir + "/cut_table.tsv"), delimiter="\t"):
    if len(r) > 10 and r[1] == a.prefix and r[2] in a.labels and (not a.step or r[3].endswith(("_step" + a.step, "_step0"))):
        rows[r[2]] = [float(x) for x in r[4:11]]   # newest row wins
miss = [l for l in a.labels if l not in rows]
if miss: raise SystemExit(f"no row for {miss} with prefix {a.prefix} in {a.dir}/cut_table.tsv (run an_token_budget.py first)")
x = [b / 1024 for b in B]
fig, ax = plt.subplots(figsize=(6.6, 4.9))
for lab in a.labels:
    y, c = rows[lab], COL.get(lab, "#7a808a")
    ax.plot(x, y, color=c, lw=2, ls="-" if lab in COL else (0, (4, 2)), marker="o", ms=5.5, mec="white", mew=1.2, zorder=3 if lab == "RLBT" else 2,
            label=f"{lab}  (full length: {y[-1]:.3f})")
ax.set_xticks(x); ax.set_xticklabels([f"{b // 1024}k" for b in B]); ax.set_ylim(0, None)
ax.set_xlabel("answer-token budget (the answer is cut here, then graded)"); ax.set_ylabel("5-set accuracy")
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.grid(axis="y", color="#e3e5e8", lw=0.8); ax.set_axisbelow(True)
if a.title: ax.set_title(a.title, loc="left", fontsize=10.5)
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.17), ncol=2, fontsize=9, handlelength=2.2, columnspacing=2.0)
fig.tight_layout(); fig.savefig(a.out, dpi=200, bbox_inches="tight"); print("wrote", a.out)
