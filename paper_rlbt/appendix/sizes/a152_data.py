# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a152_data.py (2026-11-09); only path lines differ (tests/check_copies.py).
r"""a152 (10-31): training data on the SAME 893 problems as the Qwen3-4B main table, for other models (Qwen3-1.7B, Qwen3-8B). CPU only.
Row structure = 4B file data/mc_pfx_hedge_route.parquet (1,190 rows: 659 problems x1, 180 x2, 45 x3, 9 x4); prefixes = the model's OWN first attempts cut by the
4B rules (mc.pool pfx_commit_records: first box with commit weight >= .5, not mid-word; prompt+prefix <= 9000 tokens; `multi` rule; no "next part" continuation).
NOT applied (problem set is fixed): hedge balancing, mid selection (1-3 of 4 right), screening on 0<p<1.   sample_weight = a75_model2.weights formula.
Layout: data/p893/  p893_src_g.parquet (g=0..3, 8B pool input) · <TG>_pool_g · <TG>_mid_g · <TG>_pfx_g · <TG>_scr<round>_g(.parquet|.sel.json) · struct.json · uids.parquet
  struct   : struct.json + p893_src_g from dapo_src_h (group g = chunks h with h%4==g) + uids.parquet
  reuse    : TG pool files from an existing full-DAPO pool of the same model (q17: dapo17_pool_h; same command k4 / 8192 / seed 7 / select all), renumbered per group
  mid TG g : every problem selected (probe-overlap excluded) -> <TG>_mid_g.{parquet,texts.jsonl}
  plan TG MODEL r : round r screening parts (<TG>_scr<r>_g, 4 parts): first n_p usable candidates per problem (rollout order); r>1 only replacements for
            rows dropped by the screen (ps None / "next part" continuation); prints NEW=<rows>
  final TG MODEL P : final B set <P>_B_train.parquet (+ smoke set, all-candidate pair rows, report json)
usage: python a152_data.py struct | reuse TG SRC_TG | mid TG g | plan TG MODEL r | final TG MODEL PFX | wcheck"""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import hashlib, json, math, os, sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("PROMPT_VARIANT", "plain")
sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO)); sys.path.insert(0, os.environ.get("RLBT_SETUP_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../s4_setup/data")))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

D = (_ROOT + "/scratch/"); P = D + "data/p893/"; NG = 4; MAXP9 = 9000
REF = D + "data/mc_pfx_hedge_route.parquet"
EPS = {True: 0.02, False: 0.1}; RIGHT_N = 30                       # = a56_hard_class.EPS / RIGHT_N (a75_model2.weights)
uid_of = lambda q: hashlib.md5(str(q).encode()).hexdigest()[:12]   # noqa: E731  (mc.pool.rollout_records)
jof = lambda pid: int(str(pid).split(":")[1])                      # noqa: E731  pfx_id = uid:rollout:box


def struct():
    Path(P).mkdir(parents=True, exist_ok=True)
    ref = pd.read_parquet(REF)
    us = [dict(e)["problem_uid"] for e in ref["extra_info"]]
    n = Counter(us); order = list(dict.fromkeys(us))
    fw = float(np.mean([bool(dict(e)["first_wrong"]) for e in ref["extra_info"]]))
    json.dump({"rows": len(ref), "problems": len(n), "order": order, "n": n, "first_wrong_share": fw, "hist": dict(Counter(n.values()))},
              open(P + "struct.json", "w"))
    want, parts = set(n), {g: [] for g in range(NG)}
    for h in range(12):
        s = pd.read_parquet(D + f"data/dapo_src_{h}.parquet")
        m = s["problem"].map(uid_of).isin(want).values
        parts[h % NG].append(s[m])
    tot = 0
    for g in range(NG):
        d = pd.concat(parts[g], ignore_index=True); tot += len(d)
        d.to_parquet(P + f"p893_src_{g}.parquet", index=False); print(f"[a152] p893_src_{g}: {len(d)} problems")
    assert tot == len(n) == 893, (tot, len(n))
    pd.DataFrame({"extra_info": [{"problem_uid": u} for u in order]}).to_parquet(P + "uids.parquet", index=False)
    print(f"[a152] struct ok: {len(ref)} rows, {len(n)} problems, hist {dict(Counter(n.values()))}, 4B wrong-first share {fw:.3f}")


def reuse(tg, src):
    want = set(json.load(open(P + "struct.json"))["order"])
    for g in range(NG):
        pools, texts, new = [], [], {}
        for h in [h for h in range(12) if h % NG == g]:
            pp = pd.read_parquet(D + f"data/{src}_pool_{h}.parquet")
            m = pp["problem"].map(uid_of).isin(want).values
            for old in np.where(m)[0]:
                new[(h, int(old))] = len(new)
            pools.append(pp[m])
            for line in open(D + f"data/{src}_pool_{h}.texts.jsonl"):
                r = json.loads(line)
                if r["uid"] in want:
                    r["problem_idx"] = new[(h, int(r["problem_idx"]))]; r["selected"] = True; texts.append(r)
        pool = pd.concat(pools, ignore_index=True)
        s = pd.read_parquet(P + f"p893_src_{g}.parquet")
        assert list(pool["problem"]) == list(s["problem"]), f"group {g}: pool order != p893_src order"
        assert len(texts) == 4 * len(pool), (len(texts), len(pool))
        pool.to_parquet(P + f"{tg}_pool_{g}.parquet", index=False)
        with open(P + f"{tg}_pool_{g}.texts.jsonl", "w") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in texts)
        json.dump({"reused_from": f"{src}_pool_h (same mc.pool command: k4, 8192 tokens, seed 7, select all)", "n_problems": len(pool)},
                  open(P + f"{tg}_pool_{g}.summary.json", "w"))
        print(f"[a152] {tg}_pool_{g}: {len(pool)} problems, {len(texts)} rollouts (reused from {src})")


def mid(tg, g):
    texts = [json.loads(x) for x in open(P + f"{tg}_pool_{g}.texts.jsonl")]
    probe = {str(r["uid"]) for r in json.load(open(D + "eval/probe_commit_selection.json"))}
    right = {}
    for r in texts:
        right.setdefault(r["problem_idx"], []).append(bool(r["correct"]))
        r["selected"] = str(r["uid"]) not in probe
    pd.read_parquet(P + f"{tg}_pool_{g}.parquet").to_parquet(P + f"{tg}_mid_{g}.parquet", index=False)
    with open(P + f"{tg}_mid_{g}.texts.jsonl", "w") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in texts)
    print(json.dumps({"group": g, "problems": len(right), "selected": sum(r["selected"] for r in texts) // 4,
                      "n_right_hist": dict(Counter(sum(v) for v in right.values()))}))


# ───────────────────────── candidates · rounds · weights ─────────────────────────
def candidates(tg, model):
    from transformers import AutoTokenizer
    from a56_hard_class import multi
    from mc import context as ctx
    df = pd.concat([pd.read_parquet(P + f"{tg}_pfx_{g}.parquet") for g in range(NG)], ignore_index=True)
    tok = AutoTokenizer.from_pretrained(model)
    ext = [dict(e) for e in df["extra_info"]]
    L = [len(tok.encode(ctx.turn1_prompt(tok, q, ctx.head_variant()) + e["prefix"], add_special_tokens=False)) for q, e in zip(df["problem"], ext)]
    ml = [multi(q) for q in df["problem"]]
    ok = [(not m) and n <= MAXP9 for m, n in zip(ml, L)]
    cand = {}
    for i, e in enumerate(ext):
        if ok[i]:
            cand.setdefault(e["problem_uid"], []).append(i)
    for u in cand:
        cand[u].sort(key=lambda i: jof(ext[i]["pfx_id"]))
    info = {"rows_all": len(df), "dropped_multi": int(sum(ml)), "dropped_long": int(sum(n > MAXP9 for n in L)), "rows_ok": int(sum(ok)),
            "max_prompt_plus_prefix": int(max(L))}
    return df, ext, cand, ok, info


def results(tg, upto):
    """pfx_id -> dict(ps, nxt, banks, row) over all finished rounds < upto (every non-empty part must be finished)."""
    from a56_hard_class import _load
    out = {}
    for r in range(1, upto):
        for g in range(NG):
            pq = P + f"{tg}_scr{r}_{g}.parquet"
            if not Path(pq).exists() or not json.load(open(P + f"{tg}_scr{r}_{g}.sel.json")):
                continue
            if not Path(D + f"eval/{tg}_scr{r}_{g}/summary.json").exists():
                raise SystemExit(f"[a152] round {r} part {g} not finished")
            d, ps, nxt, banks = _load(pq, P + f"{tg}_scr{r}_{g}.sel.json", [D + f"eval/{tg}_scr{r}_{g}/texts.jsonl"])
            for i in range(len(d)):
                e = dict(d["extra_info"][i])
                out[e["pfx_id"]] = {"ps": ps[i], "nxt": nxt[i], "banks": banks[i], "row": d.iloc[i]}
    return out


def plan(tg, model, rnd):
    st = json.load(open(P + "struct.json")); need_n = st["n"]
    df, ext, cand, ok, info = candidates(tg, model)
    res = results(tg, rnd)
    pick = []
    for u in st["order"]:
        cs = cand.get(u, [])
        usable = [i for i in cs if ext[i]["pfx_id"] in res and res[ext[i]["pfx_id"]]["ps"] is not None and not res[ext[i]["pfx_id"]]["nxt"]]
        fresh = [i for i in cs if ext[i]["pfx_id"] not in res]
        pick += fresh[:max(0, need_n[u] - len(usable))]
    print(f"[a152] round {rnd}: candidates {info}; rows to screen NEW={len(pick)}")
    for g in range(NG):
        idx = pick[g::NG]
        d = df.iloc[idx].reset_index(drop=True)
        d.to_parquet(P + f"{tg}_scr{rnd}_{g}.parquet", index=False)
        sel = [{"pid": i, "uid": e["problem_uid"], "problem": q, "prefix": e["prefix"], "gold": e["label"], "first_correct": not e["first_wrong"]}
               for i, (q, e) in enumerate(zip(d["problem"], [dict(x) for x in d["extra_info"]]))]
        Path(P + f"{tg}_scr{rnd}_{g}.sel.json").write_text(json.dumps(sel, ensure_ascii=False))
        print(f"[a152]   part {g}: {len(d)} rows")
    return len(pick)


def weights(ps, fw):
    """a75_model2.weights verbatim: class floor EPS (right-first class .02 when >= RIGHT_N informative right rows else .1), raw = eps + sqrt(p(1-p)),
    class total = n/2 each."""
    n = len(ps); cls = {c: [i for i in range(n) if bool(fw[i]) == c] for c in (True, False)}
    info = lambda ix: sum(0 < ps[i] < 1 for i in ix)  # noqa: E731
    eps = {True: EPS[True], False: EPS[True] if info(cls[False]) >= RIGHT_N else EPS[False]}
    raw = {i: eps[bool(fw[i])] + math.sqrt(ps[i] * (1 - ps[i])) for i in range(n)}
    sw = [0.0] * n
    for c, ix in cls.items():
        tot = sum(raw[i] for i in ix)
        for i in ix:
            sw[i] = (n / 2) * raw[i] / tot
    return sw, {"informative_wrong": info(cls[True]), "informative_right": info(cls[False]), "eps_right": eps[False]}


def wcheck():
    df = pd.read_parquet(D + "data/mc_pfx_commit_dapo_screen_plain_long9000.parquet")
    ps = [dict(e)["p_succ"] for e in df["extra_info"]]; fw = [dict(e)["first_wrong"] for e in df["extra_info"]]
    sw, s = weights(ps, fw)
    ref = np.array([dict(e)["sample_weight"] for e in df["extra_info"]])
    print(f"[a152] weights() vs stored 4B sample_weight on the full long9000 set ({len(df)} rows): max abs diff {np.abs(np.array(sw) - ref).max():.2e}", s)


def final(tg, model, pfx):
    st = json.load(open(P + "struct.json")); need_n = st["n"]
    df, ext, cand, ok, info = candidates(tg, model)
    res = results(tg, 99)
    rows, ps, banks, short, none = [], [], [], {}, []
    for u in st["order"]:
        usable = [i for i in cand.get(u, []) if ext[i]["pfx_id"] in res and res[ext[i]["pfx_id"]]["ps"] is not None and not res[ext[i]["pfx_id"]]["nxt"]]
        take = usable[:need_n[u]]
        if len(take) < need_n[u]:
            short[u] = need_n[u] - len(take)
            if not take:
                none.append(u)
        for i in take:
            r = res[ext[i]["pfx_id"]]; rows.append(r["row"]); ps.append(r["ps"]); banks.append(r["banks"])
    out = pd.DataFrame(rows).reset_index(drop=True)
    e2 = [dict(e) for e in out["extra_info"]]
    fw = [bool(e["first_wrong"]) for e in e2]
    sw, s = weights(ps, fw)
    for k, e in enumerate(e2):
        e.update(sample_weight=sw[k], p_succ=ps[k], src=tg, route_blind=True, **banks[k])
    out["extra_info"] = e2
    Path(P).mkdir(exist_ok=True)
    out.to_parquet(P + f"{pfx}_B_train.parquet", index=False)
    wr = [k for k in range(len(out)) if fw[k]]; rt = [k for k in range(len(out)) if not fw[k]]
    sm = out.iloc[wr[:32] + rt[:32]] if len(wr) >= 32 and len(rt) >= 32 else out.sample(min(64, len(out)), random_state=0)
    sm.to_parquet(P + f"{pfx}_smoke_pfx.parquet", index=False)
    # all candidate rows of the 893 problems (analog of the 4B long9000 rows used by a134/a141 Pair-SFT)
    pr = df[np.array(ok)].reset_index(drop=True); pr.to_parquet(P + f"{tg}_pairrows.parquet", index=False)
    ref = pd.read_parquet(REF)
    nk = Counter(Counter(e["problem_uid"] for e in e2).values())
    rep = {"tg": tg, "model": model, "rows": len(out), "target_rows": st["rows"], "problems_with_rows": len({e["problem_uid"] for e in e2}),
           "target_problems": st["problems"], "rows_per_problem": dict(nk), "target_rows_per_problem": st["hist"],
           "short_problems": len(short), "short_rows": int(sum(short.values())), "problems_without_any_row": len(none),
           "wrong_first": int(sum(fw)), "right_first": int(len(fw) - sum(fw)), "wrong_share": round(float(np.mean(fw)), 4),
           "target_wrong_share_4B": round(st["first_wrong_share"], 4), "screen_rounds": sorted({int(Path(f).name.split("_scr")[1].split("_")[0])
                                                                                                for f in map(str, Path(P).glob(f"{tg}_scr*_0.parquet"))}),
           **s, "informative_all": int(sum(0 < p < 1 for p in ps)), "candidate_info": info, "pair_rows": len(pr),
           "pair_rows_wrong": int(sum(dict(e)["first_wrong"] for e in pr["extra_info"])),
           "cols_equal_4B": list(out.columns) == list(ref.columns), "extra_keys_missing_vs_4B": sorted(set(dict(ref["extra_info"][0])) - set(e2[0])),
           "extra_keys_added_vs_4B": sorted(set(e2[0]) - set(dict(ref["extra_info"][0]))),
           "sw_sum_wrong": round(float(sum(sw[k] for k in wr)), 2), "sw_sum_right": round(float(sum(sw[k] for k in rt)), 2),
           "short_uids": short, "no_row_uids": none}
    Path(P + f"{pfx}_report.json").write_text(json.dumps(rep, indent=1))
    print("[a152] FINAL " + json.dumps({k: v for k, v in rep.items() if k not in ("short_uids", "no_row_uids", "candidate_info")}))
    print("[a152] candidates " + json.dumps(info))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"struct": lambda: struct(), "reuse": lambda: reuse(a[1], a[2]), "mid": lambda: mid(a[1], int(a[2])), "plan": lambda: sys.exit(0 if plan(a[1], a[2], int(a[3])) >= 0 else 1),
     "final": lambda: final(a[1], a[2], a[3]), "wcheck": lambda: wcheck()}[a[0]]()
