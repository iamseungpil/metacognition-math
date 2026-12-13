"""a239 (12-04) anchor on ALL 153 test problems (5 sets), base Qwen3-4B-Instruct-2507. Extends a238/a238b (67 mixed problems,
their generations are reused, not redone). Same filters and sampler (mc/probe.py --selection: T=1.0 top_p 1.0, cap 20,480, seed 11).
  all-wrong (50) + mixed-no-pair (5): b = one own wrong first attempt from the base k=16 eval (seed 0, a238 filter), a' = problem
     only k=8; a no-pair problem with only a usable correct attempt gets c instead of b.
  all-right (31): a' = problem only k=32 (probe settings); b = one wrong, non-truncated sample of these 32 whose first box and last
     box are both graded wrong (seed 0); c = one own correct first attempt from the base k=16 eval (a238 filter).
  build OUT    -> OUT/sel/{blind_new,blind_allright}.json, OUT/sel/build_info.json  (CPU)
  pickb OUT    -> OUT/sel/{wrong_new,right_new}.json                                  (CPU, after blind_allright generations)
  summary OUT  -> OUT/per_problem.jsonl + OUT/summary.json                             (CPU)
a238 output (/hdd_data/seungpil/scratch/eval/anchor_b4_test) is only read."""
import collections, importlib.util, json, random, sys
from pathlib import Path


def _load(name, fn):
    s = importlib.util.spec_from_file_location(name, Path(__file__).with_name(fn))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


a238 = _load("a238", "a238_anchor_test.py")
a238b = _load("a238b", "a238b_anchor_test_blind.py")
from mc.grade import boxed_spans, grade_answer  # noqa: E402  (a238 put the repo on sys.path)

OLD = Path("/hdd_data/seungpil/scratch/eval/anchor_b4_test")
K_ALLRIGHT = 32


def _pools():
    """Per uid: class (all_right / all_wrong / mixed) and the a238-filtered pools of own first attempts (base k=16 eval)."""
    from mc.rollout import load_problems
    out = {}
    for name, d in a238.SETS.items():
        m = a238._meta(d)
        ds = m.get("dataset") or json.loads((Path(d) / "summary.json").read_text())["dataset"]
        probs = load_problems(ds)
        g = collections.defaultdict(list)
        for x in open(Path(d) / "texts.jsonl"):
            if x.strip():
                t = json.loads(x)
                g[int(t["problem_id"])].append(t)
        for pid in sorted(g):
            ts, prob, uid = g[pid], probs[pid], f"{name}:{pid}"
            fin = [bool(grade_answer(str(t.get("final_answer") or ""), prob["gold"])) for t in ts]
            pools = {True: [], False: []}
            for f, t in zip(fin, ts):
                sp = boxed_spans(t["text"])
                if t["truncated"] or not sp or bool(grade_answer(sp[0][0], prob["gold"])) != f:
                    continue
                pools[f].append({"uid": uid, "problem": prob["problem"], "gold": prob["gold"],
                                 "prefix": t["text"][:sp[0][2]], "pfx_id": f"{name}:{pid}:{t['group_id']}"})
            cls = "all_right" if all(fin) else "all_wrong" if not any(fin) else "mixed"
            out[uid] = {"set": name, "cls": cls, "prob": prob, "pools": pools}
    return out


def _dump(p: Path, rows):
    p.write_text(json.dumps([{**r, "pid": j} for j, r in enumerate(rows)], ensure_ascii=False))


def build(out: Path) -> None:
    pools = _pools()
    old = {r["uid"] for r in json.loads((OLD / "sel" / "wrong_0.json").read_text())}
    assert old == {u for u, v in pools.items() if v["cls"] == "mixed" and v["pools"][True] and v["pools"][False]}, "67 mismatch"
    rng = random.Random(0)
    rest = sorted(u for u in pools if u not in old)
    wrong, right, blind, blind_ar, info = [], [], [], [], collections.defaultdict(list)
    for u in rest:
        v = pools[u]
        blank = {"uid": u, "problem": v["prob"]["problem"], "gold": v["prob"]["gold"], "prefix": "", "pfx_id": "",
                 "first_correct": False}
        if v["cls"] == "all_right":
            blind_ar.append(blank)
            if v["pools"][True]:
                right.append({**rng.choice(v["pools"][True]), "first_correct": True})
            else:
                info["all_right_no_usable_correct"].append(u)
            continue
        has_w, has_r = bool(v["pools"][False]), bool(v["pools"][True])
        if has_w:
            wrong.append({**rng.choice(v["pools"][False]), "first_correct": False})
        if has_r:
            right.append({**rng.choice(v["pools"][True]), "first_correct": True})
        if has_w or has_r:
            blind.append(blank)
        else:
            info[f"{v['cls']}_no_usable_attempt"].append(u)
    (sd := out / "sel").mkdir(parents=True, exist_ok=True)
    _dump(sd / "blind_new.json", blind)
    _dump(sd / "blind_allright.json", blind_ar)
    (sd / "wrong_k16.json").write_text(json.dumps(wrong, ensure_ascii=False))   # b rows from the base eval (no pid yet)
    (sd / "right_new.json").write_text(json.dumps([{**r, "pid": j} for j, r in enumerate(right)], ensure_ascii=False))
    cls = collections.Counter(pools[u]["cls"] for u in rest)
    info = {"n_total": len(pools), "n_old_67": len(old), "rest_by_class": dict(cls), "blind_new": len(blind),
            "blind_allright": len(blind_ar), "b_from_k16": len(wrong), "c_new": len(right),
            "c_new_allright": sum(pools[r["uid"]]["cls"] == "all_right" for r in right), **info}
    (sd / "build_info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in info.items()}))


def pickb(out: Path) -> None:
    """b for all-right problems: one wrong sample of the k=32 problem-only run (a238 filter on the probe text), seed 0."""
    sd = out / "sel"
    sel = {int(r["pid"]): r for r in json.loads((sd / "blind_allright.json").read_text())}
    by = collections.defaultdict(list)
    for x in open(out / "blind_allright" / "texts.jsonl"):
        if x.strip():
            t = json.loads(x)
            r = sel[int(t["pid"])]
            sp = boxed_spans(t["text"])
            if t["trunc"] or not sp or t["final_correct"] or grade_answer(sp[0][0], r["gold"]):
                continue
            by[r["uid"]].append({"uid": r["uid"], "problem": r["problem"], "gold": r["gold"],
                                 "prefix": t["text"][:sp[0][2]], "pfx_id": f"{r['uid']}:t1k32", "first_correct": False})
    rng = random.Random(0)
    extra = [rng.choice(by[u]) for u in sorted(by)]
    none = sorted({r["uid"] for r in sel.values()} - set(by))
    wrong = json.loads((sd / "wrong_k16.json").read_text()) + [{**r, "b_source": "t1_k32"} for r in extra]
    _dump(sd / "wrong_new.json", wrong)
    info = json.loads((sd / "build_info.json").read_text())
    info.update({"b_allright_found": len(extra), "all_right_no_wrong_in_k32": none, "b_new": len(wrong)})
    (sd / "build_info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({"b_allright_found": len(extra), "all_right_no_wrong_in_k32": len(none), "b_new": len(wrong)}))


def summary(out: Path) -> None:
    base = json.loads((OLD / "sel" / "base.json").read_text())
    old67 = sorted(r["uid"] for r in json.loads((OLD / "sel" / "wrong_0.json").read_text()))
    R = lambda sel, tx: a238b._rates(sel, tx) if tx.exists() else {}
    rate = {"ap": {**R(OLD / "blind_t1" / "sel" / "blind_0.json", OLD / "blind_t1" / "blind_0" / "texts.jsonl"),
                   **R(out / "sel" / "blind_new.json", out / "blind_new" / "texts.jsonl"),
                   **R(out / "sel" / "blind_allright.json", out / "blind_allright" / "texts.jsonl")},
            "b": {**R(OLD / "sel" / "wrong_0.json", OLD / "wrong_0" / "texts.jsonl"),
                  **R(out / "sel" / "wrong_new.json", out / "wrong_new" / "texts.jsonl")},
            "c": {**R(OLD / "sel" / "right_0.json", OLD / "right_0" / "texts.jsonl"),
                  **R(out / "sel" / "right_new.json", out / "right_new" / "texts.jsonl")}}
    info = json.loads((out / "sel" / "build_info.json").read_text())
    rows = []
    for u in sorted(base):
        r = {"uid": u, **base[u], "group": "mixed67" if u in old67 else ("all_right" if base[u]["a_rate"] == 1 else
                                                                          "all_wrong" if base[u]["a_rate"] == 0 else "mixed_no_pair")}
        for k in ("ap", "b", "c"):
            if u in rate[k]:
                z = rate[k][u]
                r[f"{k}_rate"], r[f"{k}_n"], r[f"{k}_trunc"] = z[0] / z[1], z[1], z[2]
        rows.append(r)
    (out / "per_problem.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def ci(xs):
        rng = random.Random(0)
        bs = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(10000))
        return [round(bs[250], 4), round(bs[9749], 4)]

    def block(rs, x, y):
        if not rs:
            return {"n": 0}
        d = [r[f"{x}_rate"] - r[f"{y}_rate"] for r in rs]
        return {"n": len(rs), f"{x}_rate": round(sum(r[f"{x}_rate"] for r in rs) / len(rs), 4),
                f"{y}_rate": round(sum(r[f"{y}_rate"] for r in rs) / len(rs), 4),
                "diff": round(sum(d) / len(d), 4), "ci95": ci(d)}

    bins = {"ap=0": lambda a: a == 0, "ap(0,.5]": lambda a: 0 < a <= .5, "ap(.5,1)": lambda a: .5 < a < 1, "ap=1": lambda a: a == 1}

    def comp(x, y, rs):
        rs = [r for r in rs if f"{x}_rate" in r and f"{y}_rate" in r]
        res = {"pooled": block(rs, x, y), "per_set": {s: block([r for r in rs if r["set"] == s], x, y) for s in a238.SETS}}
        res["by_ap_bin"] = {k: block([r for r in rs if f(r["ap_rate"])], x, y) for k, f in bins.items()}
        res["by_group"] = {g: block([r for r in rs if r["group"] == g], x, y)
                           for g in ("mixed67", "all_wrong", "mixed_no_pair", "all_right")}
        return res

    has = lambda r, *ks: all(f"{k}_rate" in r for k in ks)
    three = [r for r in rows if r["uid"] in old67 and has(r, "ap", "b", "c")]
    excl = {"no_ap_and_b": [r["uid"] for r in rows if not has(r, "ap", "b")],
            "no_c_and_ap": [r["uid"] for r in rows if not has(r, "ap", "c")]}
    summ = {"design": {"model": "Qwen3-4B-Instruct-2507 (base)",
                       "sampler": "mc/probe.py --selection, T=1.0 top_p 1.0, cap 20,480, seed 11; k=8 (a' for all-right: k=32)",
                       "ap": "problem only; 67 mixed from a238b, the rest new (a239)",
                       "b": "after one own wrong first attempt (text through first \\boxed; first box and final both wrong, not "
                            "truncated; seed 0). Mixed/all-wrong/no-pair: from the base k=16 eval (T=0.7 top_p .8 top_k 20). "
                            "All-right: from the T=1.0 k=32 problem-only samples (rarer failure modes; the chosen sample is also "
                            "one of the 32 a' samples)",
                       "c": "after one own correct first attempt from the base k=16 eval (same filter)",
                       "a_rate": "reference only: base k=16 eval accuracy",
                       "grader": "mc.grade via probe.score (last box of prefix+continuation)",
                       "ci": "problem-level bootstrap, 10,000 resamples, seed 0",
                       "bins": "by a' rate; a'-based diffs inside bins carry regression to the mean"},
            "build_info": info, "excluded": {k: {"n": len(v), "uids": v} for k, v in excl.items()},
            "ap_minus_b": comp("ap", "b", rows), "c_minus_ap": comp("c", "ap", rows),
            "three_way_67": {"ap_minus_b": comp("ap", "b", three), "c_minus_ap": comp("c", "ap", three),
                             "c_minus_b": comp("c", "b", three)}}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: summ[k]["pooled"] for k in ("ap_minus_b", "c_minus_ap")}
                     | {"three_67_c_minus_b": summ["three_way_67"]["c_minus_b"]["pooled"],
                        "excluded": {k: len(v) for k, v in excl.items()}}))


if __name__ == "__main__":
    {"build": build, "pickb": pickb, "summary": summary}[sys.argv[1]](Path(sys.argv[2]))
