# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a153_data.py (2026-11-09); only path lines differ (tests/check_copies.py).
r"""a153 (10-31): per-model training data for Qwen3-1.7B (q17) and Qwen3-8B (q8): each model gets its OWN difficulty-filtered problems.
Lead's rule: from the cleaned DAPO candidate pool (std3200/pool6400.parquet) keep problems with 1-3 correct of 4 attempts of THAT model
(attempts = std3200/gen_<tag>/ from a150_gen.py, correct = last \boxed vs gold, a150_build.grade_row), draw 893 at random (fixed seed), give them the 4B row
structure (659 x1, 180 x2, 45 x3, 9 x4 = 1,190 rows, assigned at random among problems with enough usable attempts), rows = the problem's own attempts cut by the
4B rule (a152_data: mc.pool.pfx_commit_records, prompt+prefix <= 9000 tokens, `multi` rule), sample_weight = a75_model2.weights (a152_data.weights).
NO hedge balancing. Also: public-stack parquet (a130_build_data format) for the 893 problems, Pair-SFT rows = all usable candidate rows of the 893 problems (a152 rule).
Everything reuses a152_data.py (its module globals P is pointed to data/pm893/<mn>/); std3200/ is only read.
Layout data/pm893/<mn>/ : select.json · pm893<mn>_pool_g.{parquet,texts.jsonl,summary.json} (g=0..3, draw order j -> group j%4) · uids.parquet · pm893_<mn>_pub_train.parquet
   -> a153_prep.sh (mid, box scores, cuts) -> struct.json (assign) -> <tg>_scr<r>_g (screen rounds) -> pm893_<mn>_B_train.parquet (+ smoke sets, pairrows, report json)
usage: a153_data.py ready MN | select MN | mid MN g | assign MN | plan MN r | final MN | smokemix MN       (MN = q17 | q8 | t4: t4 = CPU test on the partial 4B shards, writes data/pm893/t4/)"""
import glob, json, os, random, sys
from collections import Counter
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import a152_data as A  # noqa: E402  (sets PROMPT_VARIANT=plain, sys.path of the repo)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

D = A.D; PM = D + "data/pm893/"; O = D + "data/std3200/"; NG = A.NG
SEED, N_PROB, HIST4B = 20261031, 893, {4: 9, 3: 45, 2: 180, 1: 659}        # = a150_build seed · 4B main set (mc_pfx_hedge_route: problems per row count)
CFG = {"q17": ("Qwen3-1.7B", "gen_q17"), "q8": ("Qwen3-8B", "gen_q8"), "t4": ("Qwen3-4B-Instruct-2507", "gen_q4")}


def setup(mn):
    A.P = PM + mn + "/"; Path(A.P).mkdir(parents=True, exist_ok=True)
    return D + "models/" + CFG[mn][0], f"pm893{mn}", f"pm893_{mn}"        # model, tg, pfx


def shards(mn):
    S = {}
    for f in sorted(glob.glob(f"{O}{CFG[mn][1]}/shard*of8.jsonl")):
        for x in open(f):
            r = json.loads(x); S[r["uid"]] = r
    return S


def ready(mn):
    pool = pd.read_parquet(O + "pool6400.parquet"); S = shards(mn)
    miss = len(set(pool.uid) - set(S)); print(f"[a153] {mn}: {len(S)}/{len(pool)} pool problems generated, missing {miss}")
    sys.exit(0 if miss == 0 else 1)


def select(mn):
    from concurrent.futures import ProcessPoolExecutor
    from mc import context as ctx
    from mc.pool import rollout_records, select as pool_select
    import a150_build as B
    model, tg, pf = setup(mn); P = A.P
    pool = pd.read_parquet(O + "pool6400.parquet"); S = shards(mn)
    if mn == "t4":
        pool = pool[pool.uid.isin(S)].reset_index(drop=True)
    miss = set(pool.uid) - set(S); assert not miss, f"{len(miss)} pool problems without samples"
    rows = [S[u] for u in pool.uid]; assert all(len(r["texts"]) == 4 for r in rows)
    cf = P + "graded_cor.json"                                                   # grading is the slow part (~13 min) -> cached per model
    if os.path.exists(cf) and json.load(open(cf))["uids"] == list(pool.uid):
        cor = json.load(open(cf))["cor"]
    else:
        with ProcessPoolExecutor(min(48, os.cpu_count() or 8)) as ex:
            cor = list(ex.map(B.grade_row, [(r["gold"], r["texts"]) for r in rows], chunksize=16))
        json.dump({"uids": list(pool.uid), "cor": cor}, open(cf, "w"))
    nc = Counter(sum(c) for c in cor)
    probe = {str(r["uid"]) for r in json.loads(Path(D + "eval/probe_commit_selection.json").read_text())}
    val = set(pd.read_parquet(D + "data/math_val_plain.parquet")["problem"].astype(str))
    in13 = [i for i, c in enumerate(cor) if 1 <= sum(c) <= 3]
    bad = [i for i in in13 if str(rows[i]["uid"]) in probe or str(pool.problem[i]) in val]
    ok = [i for i in in13 if i not in set(bad)]                                  # sorted by pool index
    # 4B cut rule at PROBLEM level (model-free text rules + first-box length, no GPU): a problem can only get rows if one of its attempts survives the 4B row rules
    # (not a `multi` problem, has a \boxed, prompt + prefix up to the first box <= 9000 tokens).  The 4B main set only contains such problems.  Switch off: touch flags/a153_prefilter_off.
    pre_drop = {"multi": 0, "no_box": 0, "too_long": 0}; pre_on = not os.path.exists(D + "flags/a153_prefilter_off")
    if pre_on:
        from transformers import AutoTokenizer
        from a56_hard_class import multi
        from mc.grade import boxed_spans
        tok = AutoTokenizer.from_pretrained(model); keep = []
        for i in ok:
            prob = str(pool.problem[i])
            if multi(prob):
                pre_drop["multi"] += 1; continue
            head = ctx.turn1_prompt(tok, prob, ctx.head_variant()); cuts = [boxed_spans(t) for t in rows[i]["texts"]]
            Ls = [len(tok.encode(head + t[:sp[0][2]], add_special_tokens=False)) for t, sp in zip(rows[i]["texts"], cuts) if sp]
            if not Ls:
                pre_drop["no_box"] += 1
            elif min(Ls) > A.MAXP9:
                pre_drop["too_long"] += 1
            else:
                keep.append(i)
        ok_all, ok = ok, keep
    drawn = random.Random(SEED).sample(ok, min(N_PROB, len(ok)))
    ids = [rows[i]["uid"] for i in drawn]
    fin = Counter(f for r in rows for f in r["finish"])
    # ── pool-format files (what mc.pool writes), 4 groups, group g = drawn[g::4] ──
    states_n, dis = Counter(), 0
    for g in range(NG):
        idx = drawn[g::NG]; srcs, recs, parq = [], [], []
        for p, i in enumerate(idx):
            prob, gold = str(pool.problem[i]), str(pool.gold[i]); srcs.append({"problem": prob, "gold": gold})
            rr = rollout_records(srcs[-1], p, rows[i]["texts"], "plain")
            for k, r in enumerate(rr):
                dis += int(r["correct"]) != int(cor[i][k]); r["correct"] = bool(cor[i][k])   # one grader for filter and pair rule: a150 (last box)
            recs += rr
        _, summ = pool_select(srcs, recs, 4)
        for p, i in enumerate(idx):
            prob, gold = srcs[p]["problem"], srcs[p]["gold"]; states_n[summ["states"][p]] += 1
            parq.append({"data_source": "dapo", "prompt": ctx.build_math_prompt(prob, "plain"), "problem": prob, "gold": gold,
                         "reward_model": {"style": "rule", "ground_truth": gold},
                         "extra_info": {"problem": prob, "gold": gold, "level": "", "subject": "dapo", "prompt_variant": "plain", "forced_redirect": 0},
                         "state": summ["states"][p]})
        pd.DataFrame(parq).to_parquet(P + f"{tg}_pool_{g}.parquet", index=False)
        with open(P + f"{tg}_pool_{g}.texts.jsonl", "w") as fh:
            fh.writelines(json.dumps({**{k: v for k, v in r.items() if k not in ("ans", "prefix_end")}, "selected": True}, ensure_ascii=False) + "\n" for r in recs)
        json.dump({"source": f"std3200/{CFG[mn][1]} (a150_gen.py: k4, T 1.0, 12288 tokens, plain); a153_data.py select", "n_problems": len(idx),
                   "model": model}, open(P + f"{tg}_pool_{g}.summary.json", "w"))
        print(f"[a153] {tg}_pool_{g}: {len(idx)} problems, {len(recs)} attempts")
    pd.DataFrame({"extra_info": [{"problem_uid": u} for u in ids]}).to_parquet(P + "uids.parquet", index=False)
    # ── public-stack parquet (= a130_build_data.py: unique problems, verl format) ──
    from mc.context import build_math_prompt
    pub = [{"data_source": "math_dapo", "prompt": build_math_prompt(str(pool.problem[i]), "plain"), "ability": "MATH",
            "reward_model": {"style": "rule", "ground_truth": str(pool.gold[i])}, "extra_info": {"index": j, "split": "train", "problem": str(pool.problem[i])}}
           for j, i in enumerate(drawn)]
    pd.DataFrame(pub).to_parquet(P + f"{pf}_pub_train.parquet", index=False)
    ref_plain = pd.read_parquet(D + "data/pub_train_hedgeprobs.parquet")
    summ = {"model": model, "gen_tag": CFG[mn][1], "pool": len(rows), "n_correct_hist": {str(k): nc[k] for k in range(5)}, "sample_acc": round(sum(map(sum, cor)) / (4 * len(rows)), 4),
            "finish": dict(fin), "kept_1to3_of_4": len(in13), "excluded_probe_or_val": len(bad), "cut_rule_prefilter": pre_on, "removed_by_cut_rule": pre_drop, "eligible": len(ok), "drawn": len(drawn), "drawn_lt_893": len(drawn) < N_PROB,
            "drawn_n_correct_hist": dict(Counter(sum(cor[i]) for i in drawn)), "states": dict(states_n), "seed": SEED, "grade_math_vs_a150_rule_disagreements": int(dis),
            "ids": ids, "pub_cols_equal_4B": list(pd.read_parquet(P + f"{pf}_pub_train.parquet").columns) == list(ref_plain.columns)}
    json.dump(summ, open(P + "select.json", "w"))
    print("[a153] SELECT " + json.dumps({k: v for k, v in summ.items() if k != "ids"}))


def assign(mn):
    """After the cuts exist: row counts per problem = 4B structure, random among problems with enough usable candidates (4 rows first, then 3, 2, 1)."""
    model, tg, pf = setup(mn); P = A.P
    if Path(P + "struct.json").exists() and json.load(open(P + "struct.json")).get("assigned"):
        print("[a153] struct.json already assigned"); return
    order = json.load(open(P + "select.json"))["ids"]
    df, ext, cand, ok, info = A.candidates(tg, model)
    cnt = {u: len(cand.get(u, [])) for u in order}
    n = {u: 0 for u in order}; rng = random.Random(SEED + 1); short = {}
    for k in (4, 3, 2, 1):
        elig = [u for u in order if n[u] == 0 and cnt[u] >= k]                  # deterministic order, then seeded sample
        take = rng.sample(elig, min(HIST4B[k], len(elig)))
        for u in take:
            n[u] = k
        short[k] = HIST4B[k] - len(take)
    ref = pd.read_parquet(A.REF); fw = float(np.mean([bool(dict(e)["first_wrong"]) for e in ref["extra_info"]]))
    got = Counter(v for v in n.values() if v)
    st = {"assigned": True, "rows": sum(HIST4B[k] * k for k in HIST4B), "problems": len(order), "order": order, "n": n, "first_wrong_share": fw,
          "hist": {str(k): v for k, v in HIST4B.items()}, "assigned_hist": {str(k): v for k, v in sorted(got.items())},
          "assigned_rows": sum(n.values()), "assign_shortfall_problems_by_k": short, "problems_without_usable_candidate": sum(1 for u in order if cnt[u] == 0),
          "candidates_per_problem_hist": dict(sorted(Counter(cnt.values()).items())), "candidate_info": info}
    json.dump(st, open(P + "struct.json", "w"))
    print("[a153] ASSIGN " + json.dumps({k: v for k, v in st.items() if k not in ("order", "n")}))


def smokemix(mn):
    """8B memory smoke set = the 16 longest + 48 random rows of the model's own B set (a152 recipe)."""
    from transformers import AutoTokenizer
    from mc import context as ctx
    model, tg, pf = setup(mn); P = A.P
    d = pd.read_parquet(P + f"{pf}_B_train.parquet"); tok = AutoTokenizer.from_pretrained(model)
    L = [len(tok.encode(ctx.turn1_prompt(tok, q, ctx.head_variant()) + dict(e)["prefix"], add_special_tokens=False)) for q, e in zip(d["problem"], d["extra_info"])]
    top = list(np.argsort(L)[::-1][:16]); rest = [i for i in range(len(d)) if i not in set(top)]
    pick = top + list(np.random.default_rng(0).choice(rest, size=min(48, len(rest)), replace=False))
    d.iloc[pick].to_parquet(P + f"{pf}_smoke_mix.parquet", index=False)
    print(f"[a153] smoke mix: {len(pick)} rows, longest {max(L)} tokens -> {P}{pf}_smoke_mix.parquet")


if __name__ == "__main__":
    a = sys.argv[1:]; mn = a[1]
    if a[0] == "ready":
        ready(mn)
    elif a[0] == "select":
        select(mn)
    elif a[0] == "mid":
        model, tg, pf = setup(mn); A.mid(tg, int(a[2]))
    elif a[0] == "assign":
        assign(mn)
    elif a[0] == "plan":
        model, tg, pf = setup(mn); sys.exit(0 if A.plan(tg, model, int(a[2])) >= 0 else 1)
    elif a[0] == "final":
        model, tg, pf = setup(mn); A.final(tg, model, pf)
    elif a[0] == "smokemix":
        smokemix(mn)
