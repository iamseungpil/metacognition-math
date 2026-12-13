"""a237 (12-04) anchor: does a stored WRONG first attempt in context lower the solve rate of problems the base model solves blind?
Base Qwen3-4B-Instruct-2507, temperature 1.0, k=8. Three conditions on the same problems (mc_pfx_hedge_route.parquet):
  blind = problem only (fresh samples, independent of the stored attempts) · wrong = plain head + stored wrong prefix ·
  right = plain head + stored correct prefix (prefix exactly as RLBT training feeds it: extra_info.prefix).
Generation = mc/probe.py --selection (unchanged). This file only builds selections (CPU) and summarizes (CPU).
  build OUT  -> OUT/sel/<shard>.json + OUT/sel/counts.json
  summary OUT -> OUT/per_problem.jsonl + OUT/summary.json"""
import collections, glob, json, random, sys
from pathlib import Path
sys.path.insert(0, "/home/ubuntu/seungpil/metacognition-math")
import pandas as pd

D = "/hdd_data/seungpil/scratch/data/"
SRC = D + "mc_pfx_hedge_route.parquet"
SHARD = 450          # problems per probe.py call (one engine build each; a finished shard survives a kill)
CONT_CAP = 20480     # continuation cap (training); blind cap is the eval cap (38912), blind_cap20k re-scores at 20,480


def build(out: Path) -> None:
    df = pd.read_parquet(SRC)
    rng = random.Random(0)
    by = collections.defaultdict(lambda: {True: [], False: []})       # uid -> first_wrong -> rows
    for p, g, e in zip(df.problem, df.gold, df.extra_info):
        by[str(e["problem_uid"])][bool(e["first_wrong"])].append(
            {"uid": str(e["problem_uid"]), "problem": str(p), "gold": str(g), "prefix": str(e["prefix"]), "pfx_id": e["pfx_id"]})
    uids = sorted(by)
    pick = lambda u, w: rng.choice(by[u][w]) if by[u][w] else None   # one stored attempt per problem per condition (seed 0)
    cond = {"blind": [], "wrong": [], "right": []}
    for u in uids:
        r0 = (by[u][True] or by[u][False])[0]
        cond["blind"].append({**r0, "prefix": "", "pfx_id": "", "first_correct": False})
        for name, w in (("wrong", True), ("right", False)):
            if (r := pick(u, w)):
                cond[name].append({**r, "first_correct": not w})
    (sd := out / "sel").mkdir(parents=True, exist_ok=True)
    shards = {}
    for name, rows in cond.items():
        for i in range(0, len(rows), SHARD):
            part = [{**r, "pid": j} for j, r in enumerate(rows[i:i + SHARD])]
            (sd / f"{name}_{i // SHARD}.json").write_text(json.dumps(part, ensure_ascii=False))
            shards[f"{name}_{i // SHARD}"] = len(part)
    w, r = {x["uid"] for x in cond["wrong"]}, {x["uid"] for x in cond["right"]}
    counts = {"problems": len(uids), "blind": len(cond["blind"]), "wrong": len(w), "right": len(r),
              "both_wrong_and_right": len(w & r), "shards": shards}
    (sd / "counts.json").write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts))


def sibling_rates() -> dict:
    """Cross-check only: the base pool (dapo_pool_*, 4B, k=4, 8,192 cap) siblings of the stored attempt, leave-one-out
    (the stored attempt's own sample j excluded). uid -> (n_correct, n) over the other samples."""
    texts = collections.defaultdict(list)
    for f in sorted(glob.glob(D + "dapo_pool_*.texts.jsonl")):
        for x in open(f):
            if x.strip():
                t = json.loads(x)
                texts[str(t["uid"])].append((t["text"], str(t.get("correct")) == "True"))
    df = pd.read_parquet(SRC)
    used = collections.defaultdict(set)
    ok = bad = 0
    for e in df.extra_info:
        u, j = str(e["problem_uid"]), int(str(e["pfx_id"]).split(":")[1])
        if j < len(texts[u]) and texts[u][j][0].startswith(str(e["prefix"])[:500]):
            used[u].add(j); ok += 1
        else:
            bad += 1
    sib = {u: (sum(c for i, (_, c) in enumerate(texts[u]) if i not in js), len(texts[u]) - len(js)) for u, js in used.items()}
    return {"per_uid": sib, "prefix_match": ok, "prefix_nomatch": bad}


def summary(out: Path) -> None:
    sel = {}
    rate = collections.defaultdict(dict)       # cond -> uid -> [correct, n, n_trunc, correct_cap20k]
    for f in sorted((out / "sel").glob("*_*.json")):
        shard = f.stem
        cond = shard.rsplit("_", 1)[0]
        tf = out / shard / "texts.jsonl"
        if not tf.exists():
            print(f"[a237] missing {tf}"); continue
        s = {int(r["pid"]): r for r in json.loads(f.read_text())}
        for x in open(tf):
            if not x.strip():
                continue
            t = json.loads(x)
            u = s[int(t["pid"])]["uid"]
            v = rate[cond].setdefault(u, [0, 0, 0, 0])
            v[0] += bool(t["final_correct"]); v[1] += 1; v[2] += bool(t["trunc"])
            v[3] += bool(t["final_correct"]) and int(t["n_tok"]) <= CONT_CAP
    sib = sibling_rates()
    uids = sorted(set().union(*[set(rate[c]) for c in rate]))
    rows = []
    for u in uids:
        r = {"uid": u}
        for c in ("blind", "wrong", "right"):
            v = rate[c].get(u)
            r[f"{c}_rate"], r[f"{c}_n"], r[f"{c}_trunc"] = (v[0] / v[1], v[1], v[2]) if v else (None, 0, 0)
        v = rate["blind"].get(u)
        r["blind_cap20k_rate"] = v[3] / v[1] if v else None
        c, n = sib["per_uid"].get(u, (0, 0))
        r["sibling_rate"], r["sibling_n"] = (c / n if n else None), n
        rows.append(r)
    (out / "per_problem.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def mean(rs, k):
        xs = [r[k] for r in rs if r[k] is not None]
        return round(sum(xs) / len(xs), 4) if xs else None

    def block(rs, conds):
        b = {"n_problems": len(rs), **{f"{c}_rate": mean(rs, f"{c}_rate") for c in conds},
             "blind_cap20k_rate": mean(rs, "blind_cap20k_rate"), "sibling_rate": mean(rs, "sibling_rate")}
        for c in conds:
            if c != "blind" and b["blind_rate"] is not None and b[f"{c}_rate"] is not None:
                b[f"blind_minus_{c}"] = round(b["blind_rate"] - b[f"{c}_rate"], 4)
        return b

    def bins(rs, conds, key="blind_rate"):
        edges = (("0", lambda x: x == 0), ("(0,.5]", lambda x: 0 < x <= .5), ("(.5,1)", lambda x: .5 < x < 1), ("1", lambda x: x == 1))
        return {name: block([r for r in rs if r[key] is not None and f(r[key])], conds) for name, f in edges}

    have = lambda r, cs: all(r[f"{c}_rate"] is not None for c in cs)
    sets = {"common_all3": ("blind", "wrong", "right"), "wrong_problems": ("blind", "wrong"), "right_problems": ("blind", "right")}
    summ = {"design": {"model": "Qwen3-4B-Instruct-2507 (base)", "temperature": 1.0, "k": 8, "prompt": "plain, thinking off",
                       "blind_max_tokens": 38912, "continuation_max_tokens": CONT_CAP, "grader": "mc.grade via mc.probe.score (last \\boxed of prefix+continuation)",
                       "blind_source": "fresh samples (independent of stored attempts)",
                       "sibling_rate": "cross-check: other base-pool samples (k<=3, 8,192 cap), leave-one-out",
                       "sibling_prefix_match": sib["prefix_match"], "sibling_prefix_nomatch": sib["prefix_nomatch"]},
            "counts": json.loads((out / "sel" / "counts.json").read_text())}
    for name, cs in sets.items():
        rs = [r for r in rows if have(r, cs)]
        # by_sibling_rate bins on an estimate independent of the blind samples (no selection-on-blind regression)
        summ[name] = {"overall": block(rs, cs), "by_blind_rate": bins(rs, cs), "by_sibling_rate": bins(rs, cs, "sibling_rate")}
    w = summ["wrong_problems"]
    summ["headline"] = {"blind_minus_wrong_overall": w["overall"].get("blind_minus_wrong"),
                        "blind_minus_wrong_blind_gt_.5": block([r for r in rows if have(r, ("blind", "wrong")) and r["blind_rate"] > .5],
                                                               ("blind", "wrong")).get("blind_minus_wrong"),
                        "n_wrong_problems": w["overall"]["n_problems"]}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ["headline"]))


if __name__ == "__main__":
    {"build": build, "summary": summary}[sys.argv[1]](Path(sys.argv[2]))
