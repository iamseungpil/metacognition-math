"""Per-step truncation structure of RLBT training groups (H3: cap 7k -> many all-truncated groups).

Sources (read-only):
  * <lineage>/pfx_rollouts.jsonl  — one row per continuation: step, uid, problem_idx, r, trunc, gold_correct.
    A group = rows sharing `uid` (that is what the trainer's GRPO advantage groups by; when the same problem
    is drawn twice in one batch the two draws share a uid, so a few groups have 16 rows — reported as g16).
  * queue_<job>.log — verl "step:N - key:val" metrics and the [MC][PFX] / [MC][OPSD] lines.

Usage: python scripts/exp/an_trunc_groups.py [--max-step 20] [--out DIR]
"""
import argparse, collections, json, os, re

D = "/hdd_data/seungpil/scratch"
CK = f"{D}/checkpoints/mc_SPONT_PFX_gold_s3_r{{r}}_t0_tr0_bw2_rp0.25_ds0.5K32{{l}}_tcblind_kl0_chi0.28_mb16_dapoH{{t}}_r{{r}}b32"
RUNS = {  # name -> (stage A lineage, stage B lineage, queue log)
    "B0r_cap7k": (CK.format(r=7168, l="", t="b0r"), CK.format(r=7168, l="l0.25", t="b0rd"),
                  f"{D}/logs/queue_rl_TdecayB0r_s3_L20b.log"),
    "B0W20_cap20k": (CK.format(r=20480, l="", t="b0w20"), CK.format(r=20480, l="l0.25", t="b0w20d"),
                     f"{D}/logs/queue_rl_TdecayB0W20_s3_L100.log"),
}
LOG_KEYS = ["critic/rewards/mean", "actor/opsd/kl_sum", "actor/opsd/tok", "actor/pg_loss", "actor/grad_norm",
            "actor/pg_clipfrac", "response_length/clip_ratio", "response_length/mean"]
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def rollouts(paths):
    by_step = collections.defaultdict(list)
    for p in paths:
        f = os.path.join(p, "pfx_rollouts.jsonl")
        if not os.path.exists(f):
            continue
        for line in open(f):
            d = json.loads(line)
            by_step[d["step"]].append(d)
    return {s: rows[-256:] for s, rows in by_step.items()}  # a re-run step appends again: keep the last batch


def log_metrics(path):
    out = collections.defaultdict(dict)  # last occurrence wins (re-runs append to the same log)
    for line in open(path, errors="replace"):
        line = ANSI.sub("", line)
        m = re.search(r"\bstep:(\d+) - ", line)
        if m:
            s = int(m.group(1))
            for k, v in re.findall(r"([\w/]+):(?:np\.float\d*\()?(-?[\d.eE+-]+)", line[m.start():]):
                if k in LOG_KEYS:
                    out[s][k] = float(v)
        m = re.search(r"\[MC\]\[PFX\] step=(\d+) informative=(\d+)/(\d+)", line)
        if m:
            out[int(m.group(1))]["informative_logged"] = f"{m.group(2)}/{m.group(3)}"
        m = re.search(r"\[MC\]\[OPSD\] step=(\d+) .*kl_mean=([\d.]+)", line)
        if m:
            out[int(m.group(1))]["opsd_kl_mean"] = float(m.group(2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-step", type=int, default=20)
    ap.add_argument("--out", default=f"{D}/analysis/trunc_groups")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cols = ["run", "step", "n_groups", "g16", "all_trunc", "mixed_trunc", "none_trunc", "row_trunc",
            "row_r_mean", "outcome_signal_groups", "signal_rows", "informative_logged", "opsd_kl_mean"] + LOG_KEYS
    lines = ["\t".join(cols)]
    for run, (la, lb, lg) in RUNS.items():
        R, M = rollouts([la, lb]), log_metrics(lg)
        for s in range(1, a.max_step + 1):
            rows = R.get(s, [])
            g = collections.defaultdict(list)
            for d in rows:
                g[d["uid"]].append(d)
            nt = [sum(x["trunc"] for x in v) for v in g.values()]
            sig = [v for v in g.values() if len({x["r"] for x in v}) > 1]  # reward varies -> non-zero outcome advantage
            rec = dict(run=run, step=s, n_groups=len(g), g16=sum(len(v) > 8 for v in g.values()),
                       all_trunc=sum(n == len(v) for n, v in zip(nt, g.values())),
                       none_trunc=sum(n == 0 for n in nt),
                       row_trunc=sum(nt), row_r_mean=round(sum(d["r"] for d in rows) / max(len(rows), 1), 4),
                       outcome_signal_groups=len(sig), signal_rows=sum(len(v) for v in sig))
            rec["mixed_trunc"] = rec["n_groups"] - rec["all_trunc"] - rec["none_trunc"]
            rec.update(M.get(s, {}))
            lines.append("\t".join(str(rec.get(c, "NA")) for c in cols))
    tsv = os.path.join(a.out, "trunc_groups.tsv")
    open(tsv, "w").write("\n".join(lines) + "\n")
    short = ["run", "step", "n_groups", "all_trunc", "mixed_trunc", "none_trunc", "row_trunc",
             "outcome_signal_groups", "row_r_mean", "actor/opsd/kl_sum", "actor/pg_loss", "actor/grad_norm",
             "response_length/clip_ratio"]
    idx = [cols.index(c) for c in short]
    print("\t".join(c.split("/")[-1] for c in short))
    for ln in lines[1:]:
        f = ln.split("\t")
        print("\t".join(f[i][:7] for i in idx))
    print("wrote", tsv)


if __name__ == "__main__":
    main()
