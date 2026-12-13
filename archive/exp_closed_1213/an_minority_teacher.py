"""Does the frozen blind teacher prefer the WRONG continuations in minority-correct groups? (12-09)

Rows: steps 1..S of <lineage>/pfx_rollouts.jsonl (`mc.train_hook.dump_pfx`: uid = pfx_id, text = continuation,
gold_correct, trunc). Problem + stored prefix come from the training parquet (extra_info by pfx_id).
Per row, base model, teacher-forced, continuation tokens in the training teacher window [k, n) (`tctx_k`):
  lp_T = mean log p | fork_head(problem, "")      (= teacher_heads, PFX_TEACHER_CTX=blind, no PFX_BLIND_NOTE)
  lp_S = mean log p | fork_head(problem, prefix)  (= student context)
Response ids = re-tokenised text (+ <|im_end|> for non-truncated rows) — approximation of the rollout ids.
Group = (step, uid). Type by share of correct rows: all-wrong / minority (<.5) / tie / majority (>.5) / all-correct.

Usage: python scripts/exp/an_minority_teacher.py [--steps 3] [--limit N] [--out DIR]
"""
import argparse, collections, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
D = "/hdd_data/seungpil/scratch"
LIN = f"{D}/checkpoints/mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0.5K32_tcblind_kl0_chi0.28_mb16_nc_dapoHs1nocut_r7168b32"
DATA = f"{D}/data/mc_pfx_hedge_route.parquet"
MODEL = f"{D}/models/Qwen3-4B-Instruct-2507"


def gtype(c, n):
    return "all_wrong" if c == 0 else "all_correct" if c == n else "minority" if 2 * c < n else "tie" if 2 * c == n else "majority"


def auc(pos, neg):
    s = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return s / (len(pos) * len(neg))


def table(rows, keep_trunc):
    g = collections.defaultdict(list)
    for r in rows:
        if keep_trunc or not r["trunc"]:
            g[(r["step"], r["uid"])].append(r)
    out = {}
    for t in ("all_wrong", "minority", "tie", "majority", "all_correct"):
        gs = [v for v in g.values() if gtype(sum(x["ok"] for x in v), len(v)) == t]
        d = {"groups": len(gs), "rows": sum(map(len, gs))}
        for lab, ok in (("correct", True), ("wrong", False)):
            xs = [x for v in gs for x in v if x["ok"] == ok]
            for key in ("lpT", "lpS"):
                d[f"{key}_{lab}"] = sum(x[key] for x in xs) / len(xs) if xs else None
            d[f"dTS_{lab}"] = sum(x["lpT"] - x["lpS"] for x in xs) / len(xs) if xs else None
        mixed = [v for v in gs if 0 < sum(x["ok"] for x in v) < len(v)]
        if mixed:
            m = lambda v, ok, k: sum(x[k] for x in v if x["ok"] == ok) / sum(x["ok"] == ok for x in v)  # noqa: E731
            for key in ("lpT", "lpS", "dTS"):
                f = (lambda x: x["lpT"] - x["lpS"]) if key == "dTS" else (lambda x, k=key: x[k])
                for v in mixed:
                    for x in v:
                        x["_v"] = f(x)
                d[f"share_wrong_gt_correct_{key}"] = sum(m(v, False, "_v") > m(v, True, "_v") for v in mixed) / len(mixed)
                d[f"auc_correct_{key}"] = sum(auc([x["_v"] for x in v if x["ok"]], [x["_v"] for x in v if not x["ok"]]) for v in mixed) / len(mixed)
        out[t] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lineage", default=LIN)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N rows (dry test)")
    ap.add_argument("--out", default=f"{D}/analysis/minority_1209")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import pandas as pd
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from mc.shift_check import score_trees
    from mc.train_hook import fork_head, tctx_k

    rows = [json.loads(x) for x in open(os.path.join(a.lineage, "pfx_rollouts.jsonl")) if x.strip()]
    rows = [r for r in rows if 1 <= r["step"] <= a.steps]
    rows = rows[: a.limit] if a.limit else rows   # a problem drawn twice in a step -> one group of 16 (as GRPO groups it)
    src = {str(e["pfx_id"]): (str(q), str(e["prefix"])) for q, e in zip(*(pd.read_parquet(DATA)[c] for c in ("problem", "extra_info")))}
    miss = sum(r["uid"] not in src for r in rows)
    print(f"[an] rows={len(rows)} missing_pfx={miss}", flush=True)
    rows = [r for r in rows if r["uid"] in src]

    tok = AutoTokenizer.from_pretrained(MODEL)
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32,
                                                 attn_implementation="sdpa").to(dev).eval()
    by = collections.defaultdict(list)           # one tree per (uid, context): shared head, one block per row
    for i, r in enumerate(rows):
        by[r["uid"]].append(i)
    resp, kk = {}, {}
    for i, r in enumerate(rows):
        y = tok.encode(r["text"], add_special_tokens=False) + ([] if r["trunc"] else [eos])
        resp[i], kk[i] = y, tctx_k(tok, y)
    trees, plan = [], []
    for u, ix in by.items():
        q, pre = src[u]
        for ctx, head in (("T", fork_head(tok, q, "")), ("S", fork_head(tok, q, pre))):
            trees.append((head, [(len(head) - 1, [head[-1]] + resp[i], len(resp[i])) for i in ix]))
            plan += [(i, ctx) for i in ix]
    lps = score_trees(model, trees, per_token=True, log_every=20)
    assert len(lps) == len(plan), (len(lps), len(plan))
    sc = collections.defaultdict(dict)
    for (i, ctx), lp in zip(plan, lps):
        if lp is not None and len(lp) == len(resp[i]):
            w = lp[kk[i]:] or lp
            sc[i][ctx] = sum(w) / len(w)
    out_rows = [{"step": r["step"], "uid": r["uid"], "ok": bool(r["gold_correct"]), "trunc": bool(r["trunc"]), "n_tok": len(resp[i]),
                 "k": kk[i], "lpT": sc[i]["T"], "lpS": sc[i]["S"]} for i, r in enumerate(rows) if {"T", "S"} <= set(sc[i])]
    with open(os.path.join(a.out, "rows.jsonl"), "w") as fh:
        fh.writelines(json.dumps(x) + "\n" for x in out_rows)
    res = {"lineage": a.lineage, "steps": a.steps, "rows_scored": len(out_rows), "rows_in": len(rows),
           "no_trunc": table(out_rows, False), "with_trunc": table(out_rows, True)}
    name = "table_dry.json" if a.limit else "table.json"
    with open(os.path.join(a.out, name), "w") as fh:
        json.dump(res, fh, indent=1)
    for k in ("no_trunc", "with_trunc"):
        print(f"== {k}", flush=True)
        for t, d in res[k].items():
            print(t, json.dumps({x: (round(v, 4) if isinstance(v, float) else v) for x, v in d.items()}), flush=True)


if __name__ == "__main__":
    main()
