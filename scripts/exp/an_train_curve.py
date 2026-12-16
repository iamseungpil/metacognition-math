"""Per-step training curves from the runs' own records (12-13). No GPU and no evaluation job.
Controls (public code): 0/1 accuracy of the 32 x 8 fresh answers of each step = critic/score/mean in logs/pub_W200_<arm>_s3.log.
  The controls see the same problems in the same order (same file, same seed), so their curves are paired.
RLBT: a row starts from a fixed first attempt, so its curve is another quantity and gets its own panel: the share of wrong first
  answers that the continuation fixes and the share of right first answers that it breaks (pfx_rollouts.jsonl + first_wrong).
usage (two pythons, because no environment has both libraries):
  /hdd_data/seungpil/envs/simplerl/bin/python scripts/exp/an_train_curve.py OUT [--win 10]   -> OUT.csv (per step) and a block table
  /hdd_data/seungpil/envs/pbanana/bin/python  scripts/exp/an_train_curve.py OUT [--win 10]   -> OUT.png from OUT.csv"""
import argparse, collections, csv, glob, json, re
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--win", type=int, default=10); a = ap.parse_args()
D, W = __import__("os").environ.get("RLBT_WORK") or "/hdd_data/seungpil/scratch", a.win
CTL = {"RLRT": "rlrt", "RLSD": "rlsd_paper", "GRPO": "grpo", "SDPO": "sdpo", "OPSD": "opsd"}
COL = {"RLBT": "#257de0", "RLRT": "#f47230", "RLSD": "#00b894", "GRPO": "#f2a600", "SDPO": "#ee7fac", "OPSD": "#008a17"}   # one fixed colour per method
BT = ("rows", "first_wrong", "fixed", "first_right", "broken", "cut")
try:
    import pyarrow.parquet as pq
except ImportError:
    pq = None   # the figure python: OUT.csv must exist already
if pq:
    ctl = {}
    for lab, arm in CTL.items():
        for f in glob.glob(f"{D}/logs/pub_W200_{arm}_s3.log"):
            t = re.sub(r"\x1b\[[0-9;]*m", "", open(f, errors="ignore").read())
            d = {int(m.group(1)): dict(re.findall(r"(critic/score/mean|response_length/mean):(-?[\d.eE+-]+)", m.group(2))) for m in re.finditer(r"step:(\d+) - (.*)", t)}
            ctl[lab] = {s: (float(v["critic/score/mean"]), float(v.get("response_length/mean", 0))) for s, v in d.items() if "critic/score/mean" in v}
    fw = {e["problem_idx"]: bool(e["first_wrong"]) for e in pq.read_table(f"{D}/data/mc_pfx_dapoasis_base_boxed.parquet", columns=["extra_info"]).column("extra_info").to_pylist()}
    bt = collections.defaultdict(collections.Counter)
    for f in sorted(glob.glob(f"{D}/checkpoints/mc_*dapoHwrlbt*_r7168b32/pfx_rollouts.jsonl")):
        for l in open(f):
            r = json.loads(l); c = bt[r["step"]]; wrong = fw[r["problem_idx"]]; ok = bool(r["gold_correct"])
            c["rows"] += 1; c["cut"] += bool(r["trunc"]); c["first_wrong" if wrong else "first_right"] += 1; c["fixed"] += wrong and ok; c["broken"] += (not wrong) and (not ok)
    last = max([max(d) for d in ctl.values()] + list(bt))
    with open(a.out + ".csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["step"] + [f"{l}_train_acc" for l in ctl] + [f"{l}_answer_tokens" for l in ctl] + [f"RLBT_{k}" for k in BT])
        for s in range(1, last + 1):
            w.writerow([s] + [ctl[l].get(s, ("",))[0] for l in ctl] + [ctl[l].get(s, ("", ""))[1] for l in ctl] + [bt[s][k] if s in bt else "" for k in BT])
rows = {int(r["step"]): r for r in csv.DictReader(open(a.out + ".csv"))}; last = max(rows)
labs = [k[:-10] for k in next(iter(rows.values())) if k.endswith("_train_acc")]
acc = {l: {s: float(r[f"{l}_train_acc"]) for s, r in rows.items() if r[f"{l}_train_acc"] != ""} for l in labs}
rb = {s: {k: int(r[f"RLBT_{k}"]) for k in BT} for s, r in rows.items() if r["RLBT_rows"] != ""}
def win(d, s):   # the W steps that end at step s, or None when one is missing
    return [d[t] for t in range(s - W + 1, s + 1)] if all(t in d for t in range(s - W + 1, s + 1)) else None
def share(v, num, den):
    return sum(x[num] for x in v) / max(1, sum(x[den] for x in v))
if pq:
    print(f"blocks of {W} steps | controls: accuracy on the training problems (same problems, same order) | RLBT: fixed / wrong first answers, broken / right first answers, cut")
    for s in range(W, last + 1, W):
        line = "  ".join(f"{l} {sum(win(acc[l], s)) / W:.3f}" if win(acc[l], s) else f"{l}   -  " for l in labs); v = win(rb, s)
        if v:
            line += f"  | RLBT fixed {sum(x['fixed'] for x in v)}/{sum(x['first_wrong'] for x in v)} = {share(v, 'fixed', 'first_wrong'):.3f}, broken {sum(x['broken'] for x in v)}/{sum(x['first_right'] for x in v)} = {share(v, 'broken', 'first_right'):.3f}, cut {share(v, 'cut', 'rows'):.3f}"
        print(f"{s - W + 1:3d}-{s:3d}  {line}")
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit("no matplotlib in this python: run the same command with /hdd_data/seungpil/envs/pbanana/bin/python to draw " + a.out + ".png")
INK, MUTE = "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#cccccc", "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE, "axes.spines.top": False, "axes.spines.right": False})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 4.6))
def line(p, d, f, lab, col):
    xs = [s for s in sorted(d) if win(d, s)]; ys = [f(win(d, s)) for s in xs]
    if xs:
        p.plot(xs, ys, lw=2, color=col, label=f"{lab} (step {xs[-1]}: {ys[-1]:.2f})")   # the last value sits in the legend: an end label would cross the other lines
for l in labs:
    line(ax, acc[l], lambda v: sum(v) / W, l, COL[l])
line(bx, rb, lambda v: share(v, "fixed", "first_wrong"), "wrong first answers fixed", COL["RLBT"])
line(bx, rb, lambda v: share(v, "broken", "first_right"), "right first answers broken", "#84b9f3")
ax.set_title(f"Controls: accuracy on the training problems\n(mean of the last {W} steps; same problems, same order)", fontsize=9, color=INK, loc="left"); ax.set_ylabel("share of correct answers")
bx.set_title(f"RLBT: what the continuation does to the fixed first attempt\n(last {W} steps)", fontsize=9, color=INK, loc="left"); bx.set_ylabel("share of rows"); bx.set_ylim(0, None)
for p in (ax, bx):
    p.set_xlabel("training step"); p.set_xlim(0, 200); p.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.18), ncol=1); p.grid(axis="y", color="#eeeeee")
fig.tight_layout(); fig.savefig(a.out + ".png", dpi=200); print("wrote", a.out + ".png")
