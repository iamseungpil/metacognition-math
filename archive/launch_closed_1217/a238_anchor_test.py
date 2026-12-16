"""a238 (12-04) paired anchor on the 5 test sets (aime24, aime25, hmmt25, aime26, hmmt26), base Qwen3-4B-Instruct-2507.
Source = existing base k=16 eval texts (T=0.7, top_p .8, top_k 20, cap 38,912). Per test problem with >=1 wrong and >=1 correct
non-truncated solution: one wrong + one correct solution (seed 0) -> prefix = text through its FIRST \\boxed{...} (a237 format);
base model continues k=8 (mc/probe.py --selection, unchanged: T=1.0, top_p 1.0, cap 20,480, seed 11).
  (a) problem only = existing k=16 accuracy   (b) after own wrong first attempt   (c) after own correct first attempt
A solution counts as wrong/correct only if its first-box answer and its final_answer agree in correctness (so the prefix
carries the stated label). This file only builds selections (CPU) and summarizes (CPU).
  build OUT  -> OUT/sel/{wrong,right}_0.json + OUT/sel/counts.json + OUT/sel/base.json
  summary OUT -> OUT/per_problem.jsonl + OUT/summary.json"""
import collections, json, random, sys
from pathlib import Path
sys.path.insert(0, "/home/ubuntu/seungpil/metacognition-math")
from mc.grade import boxed_spans, grade_answer

E = "/hdd_data/seungpil/scratch/eval/"
SETS = {"aime24": E + "rl_base_aime24", "aime25": E + "rl_base_aime25", "hmmt25": E + "rl_base_hmmt25",
        "aime26": E + "f_base_q4_aime26", "hmmt26": E + "f_base_q4_hmmt26"}
CONT_CAP = 20480
M4B = "Qwen3-4B-Instruct-2507"


def _meta(d: str) -> dict:
    p = Path(d) / "meta.json"
    return json.loads(p.read_text()) if p.exists() else json.loads((Path(d) / "summary.json").read_text())


def build(out: Path) -> None:
    from mc.rollout import load_problems
    rng = random.Random(0)
    cond, base, counts = {"wrong": [], "right": []}, {}, {"per_set": {}}
    for name, d in SETS.items():
        m = _meta(d)
        assert str(m["model_path"]).rstrip("/").endswith(M4B) and m["protocol"] == "single" and int(m["k"]) == 16, (name, m)
        ds = m.get("dataset") or json.loads((Path(d) / "summary.json").read_text())["dataset"]
        probs = load_problems(ds)
        g = collections.defaultdict(list)
        for x in open(Path(d) / "texts.jsonl"):
            if x.strip():
                t = json.loads(x)
                g[int(t["problem_id"])].append(t)
        c = collections.Counter()
        for pid in sorted(g):
            ts, prob = g[pid], probs[pid]
            assert len(ts) == 16 and str(ts[0]["gold"]) == prob["gold"], (name, pid)
            fin = [bool(grade_answer(str(t.get("final_answer") or ""), prob["gold"])) for t in ts]
            uid = f"{name}:{pid}"
            base[uid] = {"set": name, "a_rate": sum(fin) / 16,
                         "a_cap20k_rate": sum(f and int(t["n_tok"]) <= CONT_CAP for f, t in zip(fin, ts)) / 16}
            if all(fin):
                c["all_right"] += 1; continue
            if not any(fin):
                c["all_wrong"] += 1; continue
            pools = {True: [], False: []}
            for f, t in zip(fin, ts):
                sp = boxed_spans(t["text"])
                if t["truncated"] or not sp:
                    c["skip_trunc_or_nobox"] += 1; continue
                if bool(grade_answer(sp[0][0], prob["gold"])) != f:
                    c["skip_first_box_disagrees"] += 1; continue
                pools[f].append({"uid": uid, "problem": prob["problem"], "gold": prob["gold"],
                                 "prefix": t["text"][:sp[0][2]], "pfx_id": f"{name}:{pid}:{t['group_id']}"})
            if not (pools[True] and pools[False]):
                c["mixed_but_no_eligible_pair"] += 1; continue
            c["mixed_used"] += 1
            cond["wrong"].append({**rng.choice(pools[False]), "first_correct": False})
            cond["right"].append({**rng.choice(pools[True]), "first_correct": True})
        counts["per_set"][name] = {"problems": len(g), **c, "source": d}
    (sd := out / "sel").mkdir(parents=True, exist_ok=True)
    for name, rows in cond.items():
        (sd / f"{name}_0.json").write_text(json.dumps([{**r, "pid": j} for j, r in enumerate(rows)], ensure_ascii=False))
    (sd / "base.json").write_text(json.dumps(base))
    counts["mixed_total"] = len(cond["wrong"])
    (sd / "counts.json").write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts))


def summary(out: Path) -> None:
    base = json.loads((out / "sel" / "base.json").read_text())
    rate = {}
    for c in ("wrong", "right"):
        s = {int(r["pid"]): r for r in json.loads((out / "sel" / f"{c}_0.json").read_text())}
        v = collections.defaultdict(lambda: [0, 0, 0])
        for x in open(out / f"{c}_0" / "texts.jsonl"):
            if x.strip():
                t = json.loads(x)
                z = v[s[int(t["pid"])]["uid"]]
                z[0] += bool(t["final_correct"]); z[1] += 1; z[2] += bool(t["trunc"])
        rate[c] = v
    rows = []
    for u in sorted(set(rate["wrong"]) & set(rate["right"])):
        r = {"uid": u, **base[u]}
        for c, k in (("wrong", "b"), ("right", "c")):
            r[f"{k}_rate"], r[f"{k}_n"], r[f"{k}_trunc"] = rate[c][u][0] / rate[c][u][1], rate[c][u][1], rate[c][u][2]
        rows.append(r)
    (out / "per_problem.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    diffs = {"a_minus_b": lambda r: r["a_rate"] - r["b_rate"], "c_minus_a": lambda r: r["c_rate"] - r["a_rate"],
             "c_minus_b": lambda r: r["c_rate"] - r["b_rate"]}

    def ci(xs):
        rng = random.Random(0)
        bs = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(10000))
        return [round(bs[250], 4), round(bs[9749], 4)]

    def block(rs):
        if not rs:
            return {"n_problems": 0}
        mean = lambda f: round(sum(map(f, rs)) / len(rs), 4)
        b = {"n_problems": len(rs), **{k: mean(lambda r, k=k: r[k]) for k in ("a_rate", "a_cap20k_rate", "b_rate", "c_rate")},
             "b_trunc_frac": round(sum(r["b_trunc"] for r in rs) / sum(r["b_n"] for r in rs), 4),
             "c_trunc_frac": round(sum(r["c_trunc"] for r in rs) / sum(r["c_n"] for r in rs), 4)}
        for k, f in diffs.items():
            b[k] = {"mean": mean(f), "ci95": ci([f(r) for r in rs])}
        return b

    def with_bins(rs):
        return {"all": block(rs), "a_le_.5": block([r for r in rs if r["a_rate"] <= .5]),
                "a_gt_.5": block([r for r in rs if r["a_rate"] > .5])}

    summ = {"design": {"model": "Qwen3-4B-Instruct-2507 (base)", "k_cont": 8, "cont_sampling": "T=1.0 top_p 1.0 (mc/probe.py)",
                       "cont_max_tokens": CONT_CAP, "a_source": "existing k=16 eval (T=0.7 top_p .8 top_k 20, cap 38,912)",
                       "a_cap20k_rate": "a counting only solutions with n_tok <= 20,480",
                       "prefix": "solution text through its first \\boxed{...}", "grader": "mc.grade (probe.score: last box of prefix+continuation)",
                       "ci": "problem-level bootstrap, 10,000 resamples, seed 0", "split": "by a_rate (problem-only accuracy)"},
            "counts": json.loads((out / "sel" / "counts.json").read_text()),
            "pooled": with_bins(rows), "per_set": {s: with_bins([r for r in rows if r["set"] == s]) for s in SETS}}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    p = summ["pooled"]["all"]
    print(json.dumps({k: p.get(k) for k in ("n_problems", "a_rate", "b_rate", "c_rate", "a_minus_b", "c_minus_a", "c_minus_b")}))


if __name__ == "__main__":
    {"build": build, "summary": summary}[sys.argv[1]](Path(sys.argv[2]))
