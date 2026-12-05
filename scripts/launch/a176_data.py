r"""a176 (11-06): THINKING-MODE data for Qwen3-1.7B (MN=q17k) and Qwen3-8B (MN=q8k) = the a153/a171 pipeline with MC_THINK=1.
Same rules as q17t44/q8t22 (a153_data.py select · a152_data mid/plan/final · a171_unify fill), only:
  (i)   attempts: std3200/gen_<MN>/ from a150_gen.py with MC_THINK=1 at the whole-solution training cap (1.7B 24,576 · 8B 32,768: «right within the
        training budget»), 16 shards of 400 (a176_chain generates all 16; `select` uses the generated shards and refuses (exit 4)
        if fewer than 893 problems are eligible),
  (ii)  prompt+prefix cap MAXP 1.7B 24,576 · 8B 32,768 (32k smoke gen on DAPO: first box beyond 16k/24k/32k = 1.7B 21/6/0.4 %, 8B 30/14/2 %) instead of 9,000 (prefixes that do not fit are dropped and counted),
  (iii) commit threshold t recomputed on the thinking-mode box scores with the a171 rule: first-box pass rate (commit >= t and no
        mid-text veto, over rollouts with a box) closest to the 4B@.5 value .757 (grid .01; `thr` writes thr.json),
  (iv)  Pair-SFT and smoke helpers see the same folder.  Everything is written to data/pm893/<MN>/ only; nothing else is touched.
usage: MC_THINK=1 python a176_data.py ready|select|lenstats|thr|cut|assign|final|fill|smokemix MN  |  mid MN g  |  plan MN r"""
import json, os, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
assert os.environ.get("MC_THINK") == "1", "a176: export MC_THINK=1 (thinking-mode prompts)"
import a152_data as A  # noqa: E402
import a153_data as B  # noqa: E402

PASS_4B = 0.757
CONF = {"q17k": ("Qwen3-1.7B", "gen_q17k", 24576, 24576), "q8k": ("Qwen3-8B", "gen_q8k", 32768, 32768)}   # model, gen tag, prompt+prefix cap, gen = whole-solution cap


def shards16(mn):
    """= a153_data.shards for the 16-shard thinking generation (shard<i>of16.jsonl)."""
    import glob
    S = {}
    for f in sorted(glob.glob(f"{B.O}{B.CFG[mn][1]}/shard*of16.jsonl")):
        for x in open(f):
            r = json.loads(x); S[r["uid"]] = r
    return S


B.shards = shards16


def setup(mn):
    model, gen, maxp, _ = CONF[mn]
    B.CFG[mn] = (model, gen); A.MAXP9 = maxp
    return B.setup(mn)          # -> model path, tg, pf ; sets A.P = data/pm893/<mn>/


def select_subset(mn):
    """B.select on the generated shards only (the t4 path of a153_data restricts the pool the same way); refuses (exit 4) if < 893 eligible."""
    S = B.shards(mn); orig = B.pd.read_parquet
    def rp(p, *a, **k):
        d = orig(p, *a, **k)
        return d[d.uid.isin(S)].reset_index(drop=True) if str(p).endswith("pool6400.parquet") else d
    B.pd.read_parquet = rp
    try:
        B.select(mn)
    finally:
        B.pd.read_parquet = orig
    s = json.load(open(A.P + "select.json")); s.update(pool_generated=len(S), gen_max_tokens=CONF[mn][3], thinking=True)
    json.dump(s, open(A.P + "select.json", "w"))
    if s["drawn"] < B.N_PROB:
        os.rename(A.P + "select.json", A.P + "select_short.json")
        print(f"[a176] SHORT eligible {s['eligible']} < {B.N_PROB} on {len(S)} problems - generate more shards"); sys.exit(4)


def lenstats(mn):
    """Lengths of the drawn problems' attempts (coordinator 11-06): share cut at the gen cap, share > 16k, first-box position (prompt+prefix tokens) vs MAXP."""
    from transformers import AutoTokenizer
    from mc import context as ctx
    from mc.grade import boxed_spans
    model, tg, pf = setup(mn)
    ids = set(json.load(open(A.P + "select.json"))["ids"]); S = B.shards(mn); tok = AutoTokenizer.from_pretrained(model)
    pool = __import__("pandas").read_parquet(B.O + "pool6400.parquet"); prob = dict(zip(pool.uid, pool.problem))
    nt, fin, fb, nbox = [], [], [], 0
    for u in ids:
        r = S[u]; head = ctx.turn1_prompt(tok, str(prob[u]), ctx.head_variant())
        for t, n, f in zip(r["texts"], r["n_tok"], r["finish"]):
            nt.append(n); fin.append(f == "length"); sp = boxed_spans(t)
            if sp:
                nbox += 1; fb.append(len(tok.encode(head + t[:sp[0][2]], add_special_tokens=False)))
    q = lambda v, p: sorted(v)[int(p * (len(v) - 1))] if v else None  # noqa: E731
    out = {"attempts": len(nt), "gen_cap": CONF[mn][3], "cut_at_gen_cap": round(sum(fin) / len(nt), 4), "gt16k": round(sum(n > 16384 for n in nt) / len(nt), 4), "tok_p50": q(nt, .5), "tok_p90": q(nt, .9), "with_box": round(nbox / len(nt), 4),
           "first_box_p50": q(fb, .5), "first_box_p90": q(fb, .9), "first_box_gt16k": round(sum(x > 16384 for x in fb) / max(len(fb), 1), 4),
           "first_box_gt24k": round(sum(x > 24576 for x in fb) / max(len(fb), 1), 4), "maxp": A.MAXP9,
           "first_box_over_maxp_of_all_attempts": round(sum(x > A.MAXP9 for x in fb) / len(nt), 4),
           "opener_think": round(sum(t.startswith("<think>\n") for u in ids for t in S[u]["texts"]) / len(nt), 4)}
    json.dump(out, open(A.P + "lenstats.json", "w"))
    print("[a176] LENSTATS " + json.dumps(out))


def thr(mn):
    import mc.pool as mp
    model, tg, pf = setup(mn); texts, boxes = [], []
    for g in range(A.NG):
        texts.append([json.loads(x) for x in open(A.P + f"{tg}_mid_{g}.texts.jsonl")])
        boxes.append([json.loads(x) for x in open(A.D + f"eval/box_scores_{tg}_{g}/box_scores.jsonl")])
    curve = {}
    for t100 in range(5, 96):
        n_rows = n_box = 0
        for g in range(A.NG):
            recs, s = mp.pfx_commit_records(texts[g], boxes[g], thr=t100 / 100)
            n_rows += s["n_rows"]; n_box += s["n_rollouts"] - s["n_no_box"]
        curve[t100 / 100] = n_rows / max(n_box, 1)
    t = min(curve, key=lambda x: (abs(curve[x] - PASS_4B), -x))
    out = {"t": t, "pass": round(curve[t], 4), "pass_at_.5": round(curve[0.5], 4), "target": PASS_4B, "within_1pp": abs(curve[t] - PASS_4B) <= 0.01,
           "curve": {str(k): round(v, 4) for k, v in curve.items()}}
    json.dump(out, open(A.P + "thr.json", "w"))
    print("[a176] THR " + json.dumps({k: v for k, v in out.items() if k != "curve"}))


def cut(mn):
    import mc.pool as mp
    model, tg, pf = setup(mn); T = json.load(open(A.P + "thr.json"))["t"]
    orig = mp.pfx_commit_records
    mp.pfx_commit_records = lambda texts, rows, thr=0.5, **kw: orig(texts, rows, thr=T, **kw)   # = a171 cut: threshold .5 -> T
    for g in range(A.NG):
        if os.path.exists(A.P + f"{tg}_pfx_{g}.parquet"):
            continue
        mp.main(["--pfx_from", A.P + f"{tg}_mid_{g}.texts.jsonl", "--commit_scores", A.D + f"eval/box_scores_{tg}_{g}/box_scores.jsonl",
                 "--probe_selection", A.D + "eval/probe_commit_selection.json", "--val", A.D + "data/math_val_plain.parquet",
                 "--model_path", model, "--out", A.P + f"{tg}_pfx_{g}.parquet"])
    print(f"[a176] cut ok t={T}")


def fill(mn):
    os.environ["MN"] = "q17t44"
    import a171_unify as U                                   # reuse its fill(); only the folder/names/threshold globals are pointed here
    model, tg, pf = setup(mn)
    U.NEWDIR, U.PF, U.TG, U.T = A.P, pf, tg, json.load(open(A.P + "thr.json"))["t"]
    U.fill()
    rep = json.load(open(A.P + f"{pf}_report.json")); rep.update(maxp=A.MAXP9, gen_max_tokens=CONF[mn][3], thinking=True)
    json.dump(rep, open(A.P + f"{pf}_report.json", "w"), indent=1)


def main():
    a = sys.argv[1:]; cmd, mn = a[0], a[1]
    model, tg, pf = setup(mn)
    if cmd == "ready":
        B.ready(mn)
    elif cmd == "select":
        select_subset(mn)
    elif cmd == "lenstats":
        lenstats(mn)
    elif cmd == "mid":
        A.mid(tg, int(a[2]))
    elif cmd == "thr":
        thr(mn)
    elif cmd == "cut":
        cut(mn)
    elif cmd == "assign":
        B.assign(mn)
    elif cmd == "plan":
        sys.exit(0 if A.plan(tg, model, int(a[2])) >= 0 else 1)
    elif cmd == "final":
        A.final(tg, model, pf)
    elif cmd == "fill":
        fill(mn)
    elif cmd == "smokemix":
        B.smokemix(mn)
    else:
        sys.exit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
