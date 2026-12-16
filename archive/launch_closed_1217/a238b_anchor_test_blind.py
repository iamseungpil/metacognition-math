"""a238b (12-04) fair problem-only arm for a238: (a') = same 67 test problems, problem only, sampled with exactly the
(b)/(c) sampler (mc/probe.py --selection, unchanged: T=1.0, top_p 1.0, cap 20,480, k=8, seed 11). Selection reuses
a238.build (deterministic, seed 0) and turns its wrong_0 rows into blind rows with prefix "" (a237 "blind" format).
  build OUT -> OUT/blind_t1/sel/blind_0.json (+ a238 reference sel copies: wrong_0, right_0, base, counts)
  merge OUT -> OUT/summary_t1.json + OUT/blind_t1/per_problem_t1.jsonl   (CPU; skips with rc 0 if b/c or a' not there yet)
OUT = a238 output dir (/hdd_data/seungpil/scratch/eval/anchor_b4_test). a238 files are only read, never written."""
import importlib.util, json, random, sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("a238", Path(__file__).with_name("a238_anchor_test.py"))
a238 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(a238)


def build(out: Path) -> None:
    bd = out / "blind_t1"
    a238.build(bd)                                   # writes bd/sel/{wrong_0,right_0,base,counts}.json only
    rows = json.loads((bd / "sel" / "wrong_0.json").read_text())
    blind = [{**r, "prefix": "", "pfx_id": "", "first_correct": False} for r in rows]
    (bd / "sel" / "blind_0.json").write_text(json.dumps(blind, ensure_ascii=False))
    print(json.dumps({"blind_problems": len(blind)}))


def _rates(sel_f: Path, texts_f: Path) -> dict:
    s = {int(r["pid"]): r for r in json.loads(sel_f.read_text())}
    v = {}
    for x in open(texts_f):
        if x.strip():
            t = json.loads(x)
            z = v.setdefault(s[int(t["pid"])]["uid"], [0, 0, 0])
            z[0] += bool(t["final_correct"]); z[1] += 1; z[2] += bool(t["trunc"])
    return v


def merge(out: Path) -> None:
    bd = out / "blind_t1"
    need = [bd / "sel" / "blind_0.json", bd / "blind_0" / "texts.jsonl"] + \
           [out / "sel" / f"{c}_0.json" for c in ("wrong", "right")] + [out / f"{c}_0" / "texts.jsonl" for c in ("wrong", "right")]
    miss = [str(p) for p in need if not p.exists()]
    if miss:
        print(f"[a238b] merge skipped, missing: {miss}"); return
    uid_ref = [r["uid"] for r in json.loads((out / "sel" / "wrong_0.json").read_text())]
    uid_me = [r["uid"] for r in json.loads((bd / "sel" / "blind_0.json").read_text())]
    if uid_ref != uid_me:
        print(f"[a238b] WARNING problem lists differ: a238 {len(uid_ref)} vs a238b {len(uid_me)}; using the intersection")
    base = json.loads((out / "sel" / "base.json").read_text())
    rate = {"ap": _rates(bd / "sel" / "blind_0.json", bd / "blind_0" / "texts.jsonl"),
            "b": _rates(out / "sel" / "wrong_0.json", out / "wrong_0" / "texts.jsonl"),
            "c": _rates(out / "sel" / "right_0.json", out / "right_0" / "texts.jsonl")}
    rows = []
    for u in sorted(set(rate["ap"]) & set(rate["b"]) & set(rate["c"])):
        r = {"uid": u, **base[u]}
        for k in ("ap", "b", "c"):
            z = rate[k][u]
            r[f"{k}_rate"], r[f"{k}_n"], r[f"{k}_trunc"] = z[0] / z[1], z[1], z[2]
        rows.append(r)
    (bd / "per_problem_t1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    diffs = {"ap_minus_b": lambda r: r["ap_rate"] - r["b_rate"], "c_minus_ap": lambda r: r["c_rate"] - r["ap_rate"],
             "c_minus_b": lambda r: r["c_rate"] - r["b_rate"]}

    def ci(xs):
        rng = random.Random(0)
        bs = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(10000))
        return [round(bs[250], 4), round(bs[9749], 4)]

    def block(rs):
        if not rs:
            return {"n_problems": 0}
        mean = lambda f: round(sum(map(f, rs)) / len(rs), 4)
        b = {"n_problems": len(rs), **{k: mean(lambda r, k=k: r[k]) for k in ("ap_rate", "b_rate", "c_rate", "a_rate", "a_cap20k_rate")}}
        for k in ("ap", "b", "c"):
            b[f"{k}_trunc_frac"] = round(sum(r[f"{k}_trunc"] for r in rs) / sum(r[f"{k}_n"] for r in rs), 4)
        for k, f in diffs.items():
            b[k] = {"mean": mean(f), "ci95": ci([f(r) for r in rs])}
        return b

    def with_bins(rs):
        return {"all": block(rs), "ap_le_.5": block([r for r in rs if r["ap_rate"] <= .5]),
                "ap_gt_.5": block([r for r in rs if r["ap_rate"] > .5])}

    summ = {"design": {"model": "Qwen3-4B-Instruct-2507 (base)", "sampler_all_arms": "mc/probe.py --selection, T=1.0 top_p 1.0, "
                       "cap 20,480, k=8, seed 11", "ap": "problem only (prefix empty), same problems as b/c",
                       "b": "after own wrong first box (a238 wrong_0)", "c": "after own correct first box (a238 right_0)",
                       "a_rate / a_cap20k_rate": "reference only: old k=16 eval (T=0.7 top_p .8 top_k 20, cap 38,912)",
                       "grader": "mc.grade via probe.score (last box of prefix+continuation)",
                       "ci": "problem-level bootstrap, 10,000 resamples, seed 0",
                       "split": "by ap_rate (a', the fair problem-only accuracy; note: split on a' itself, so ap-based "
                                "diffs inside bins carry regression to the mean; c_minus_b does not)",
                       "problem_lists_identical": uid_ref == uid_me},
            "pooled": with_bins(rows), "per_set": {s: with_bins([r for r in rows if r["set"] == s]) for s in a238.SETS}}
    (out / "summary_t1.json").write_text(json.dumps(summ, indent=1))
    p = summ["pooled"]["all"]
    print(json.dumps({k: p.get(k) for k in ("n_problems", "ap_rate", "b_rate", "c_rate", "ap_minus_b", "c_minus_ap", "c_minus_b")}))


if __name__ == "__main__":
    {"build": build, "merge": merge}[sys.argv[1]](Path(sys.argv[2]))
