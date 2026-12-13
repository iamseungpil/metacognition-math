#!/usr/bin/env python
r"""a261 (12-10) internal signal at forks, analysis only.

Forks (forks_1210/cases_{A,B,C}.jsonl): first place where a wrong sample commits to something the right samples of
the same problem do not. Question: is the model itself unsure there? For each wrong sample and its recorded right
sample (ok_ref_i), rebuild the eval prompt (mc.context.turn1_prompt, PROMPT_VARIANT from env like a259), teacher-force
prompt + text (text cut to 30k tokens) through the frozen base and the trained model (bf16, batch 1), and keep per
token: log p(actual), entropy, top-1 prob, rank of actual, top-1 id. Then (1) fork window vs 200 random windows,
(2) first divergent token, (3) label-free entropy-window detector + paired wrong/right, (4) base vs trained.
usage: a261_fork_signal.py [--dry N] [--cpu_tiny N]
  --dry N       no model: build inputs for all texts, check fork alignment, print N examples, run the analysis on
                synthetic token stats (writes to OUT/dry/)
  --cpu_tiny N  real forward of the trained model on CPU for N texts cut to 256 tokens (checks the forward code)
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("/home/ubuntu/seungpil/metacognition-math")
sys.path.insert(0, str(ROOT))
from mc import context as ctx  # noqa: E402
from mc.grade import grade_math  # noqa: E402
from mc.rollout import load_problems  # noqa: E402

EV = Path("/hdd_data/seungpil/scratch/eval")
FK = Path("/hdd_data/seungpil/scratch/analysis/forks_1210")
OUT = Path("/hdd_data/seungpil/scratch/analysis/fork_signal_1210")
MODELS = {"base": "/hdd_data/seungpil/scratch/models/Qwen3-4B-Instruct-2507",
          "trained": "/hdd_data/seungpil/scratch/models/merged_TdecayB0r_s3_step20_step20"}
SETS = {"aime24": "hf:HuggingFaceH4/aime_2024:train", "aime25": "hf:math-ai/aime25:test",
        "aime26": "hf:MathArena/aime_2026:train", "hmmt25": "hf:MathArena/hmmt_feb_2025:train",
        "hmmt26": "hf:MathArena/hmmt_feb_2026:train"}
MAXT, PAD, NRAND, W, STRIDE, NEAR, CAP = 30000, 40, 200, 64, 16, 300, 110
METRICS = ("ent", "nlp", "neg_min_top1", "max_surp")   # all oriented: higher = more unsure / surprised


def load_inputs(tok):
    cases = []
    for f in "ABC":
        for j, l in enumerate(open(FK / f"cases_{f}.jsonl")):
            d = json.loads(l); d["cid"] = f"{f}{j}"; cases.append(d)
    probs = {s: load_problems(ds) for s, ds in SETS.items()}
    files = {}
    texts = {}   # key "m|set|i" -> record

    def get(m, s, i):
        key = f"{m}|{s}|{i}"
        if key not in texts:
            if (m, s) not in files:
                files[(m, s)] = [json.loads(x) for x in open(EV / f"{m}_{s}" / "texts.jsonl")]
            r = files[(m, s)][i]
            pid = int(r["problem_id"]); assert str(probs[s][pid]["gold"]) == str(r["gold"]), key
            text = r["text"]
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            ids, offs = enc["input_ids"][:MAXT], enc["offset_mapping"][:MAXT]
            bx = text.find("\\boxed")
            texts[key] = {"key": key, "set": s, "pid": pid, "gold": str(r["gold"]), "text": text, "ids": ids,
                          "starts": [o[0] for o in offs], "n_full": len(enc["input_ids"]),
                          "ok": bool(grade_math(text, str(r["gold"]))),
                          "p_ids": tok.encode(ctx.turn1_prompt(tok, probs[s][pid]["problem"]), add_special_tokens=False),
                          "box_tok": None if bx < 0 else bisect.bisect_right([o[0] for o in offs], bx) - 1}
        return texts[key]

    for d in cases:
        s = d["k"].split(":")[0]
        d["wkey"] = get(d["m"], s, d["i"])["key"]
        d["rkey"] = get(d["ok_ref_i"][0], s, d["ok_ref_i"][1])["key"]
    assert len(texts) <= CAP, len(texts)
    return cases, texts


def c2t(rec, c):
    return bisect.bisect_right(rec["starts"], c) - 1


def locate(d, w, r):
    """fork token span and first divergent token (best effort) in the wrong text."""
    t, lang = w["text"], d["lang"]
    occ = [m.start() for m in re.finditer(re.escape(lang), t)]
    c0 = min(occ, key=lambda c: abs(c - d["fork_char"]))
    c1 = c0 + len(lang)
    t0, t1 = c2t(w, c0), c2t(w, c1 - 1)
    rt = r["text"]; div_c, how = None, "first_token"
    for m in re.finditer(r"\d+(?:\.\d+)?|[A-Za-z]{3,}", lang):
        g = m.group()
        absent = (re.search(rf"(?<![\d.]){re.escape(g)}(?![\d])", rt) is None) if g[0].isdigit() \
            else (g.lower() not in rt.lower())
        if absent:
            div_c, how = c0 + m.start(), "absent_in_right_" + ("num" if g[0].isdigit() else "word"); break
    if div_c is None:
        m = re.search(r"\d", lang)
        div_c, how = (c0 + m.start(), "first_num") if m else (c0, "first_token")
    return t0, t1, c2t(w, div_c), how


@np.errstate(all="ignore")
def forward_stats(model, rec, dev, maxt=MAXT):
    import torch  # noqa: PLC0415
    ids = rec["ids"][:maxt]; P = len(rec["p_ids"])
    x = torch.tensor([rec["p_ids"] + ids], device=dev)
    with torch.no_grad():
        h = model.model(input_ids=x).last_hidden_state[0, P - 1:P - 1 + len(ids)]
        tgt = x[0, P:P + len(ids)]
        out = {k: [] for k in ("lp", "ent", "top1", "rank", "top1_id")}
        for a in range(0, len(ids), 1024):
            lg = model.lm_head(h[a:a + 1024]).float(); lsm = torch.log_softmax(lg, -1); tg = tgt[a:a + 1024]
            lpa = lsm.gather(1, tg[:, None])[:, 0]; mx, am = lsm.max(-1)
            out["lp"].append(lpa); out["ent"].append(-(lsm.exp() * lsm).sum(-1)); out["top1"].append(mx.exp())
            out["rank"].append((lsm > lpa[:, None]).sum(-1)); out["top1_id"].append(am)
            del lg, lsm
    return {k: torch.cat(v).cpu().numpy() for k, v in out.items()}


def win_metrics(st, a, b):
    lp = st["lp"][a:b]
    return {"ent": float(st["ent"][a:b].mean()), "nlp": float(-lp.mean()),
            "neg_min_top1": float(-st["top1"][a:b].min()), "max_surp": float(-lp.min())}


def pct(v, arr):
    arr = np.asarray(arr); return float(100 * ((arr < v).mean() + 0.5 * (arr == v).mean()))


def sliding(ent, w=W, stride=STRIDE):
    if len(ent) < w:
        return np.array([0]), np.array([ent.mean()])
    cs = np.concatenate([[0], np.cumsum(ent)]); s = np.arange(0, len(ent) - w + 1, stride)
    return s, (cs[s + w] - cs[s]) / w


def sign_p(k, n):
    if n == 0:
        return None
    k = min(k, n - k); return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def summ(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not xs:
        return {"n": 0}
    a = np.asarray(xs, float)
    return {"n": len(a), "mean": round(float(a.mean()), 4), "median": round(float(np.median(a)), 4),
            "q25": round(float(np.quantile(a, .25)), 4), "q75": round(float(np.quantile(a, .75)), 4)}


def paired(w, r):
    pr = [(a, b) for a, b in zip(w, r) if a is not None and b is not None]
    if not pr:
        return {"n": 0}
    d = np.array([a - b for a, b in pr]); gt = int((d > 0).sum()); lt = int((d < 0).sum())
    return {"n": len(pr), "mean_diff": round(float(d.mean()), 4), "median_diff": round(float(np.median(d)), 4),
            "pair_auc_wrong_gt_right": round((gt + 0.5 * (len(d) - gt - lt)) / len(d), 4),
            "sign_p": sign_p(gt, gt + lt)}


def analyse(cases, texts, stats, out_dir):
    rng = np.random.default_rng(0)
    gthr = {}   # pooled 95th pct of windowed entropy, per model
    for mn in stats:
        allv = np.concatenate([sliding(stats[mn][k]["ent"])[1] for k in stats[mn]])
        gthr[mn] = float(np.quantile(allv, 0.95))
    rows = []
    for d in cases:
        w, r = texts[d["wkey"]], texts[d["rkey"]]
        t0, t1, td, how = locate(d, w, r)
        row = {"cid": d["cid"], "k": d["k"], "kind": d["kind"], "wrong": d["wkey"], "right": d["rkey"],
               "right_graded_ok": r["ok"], "wrong_graded_ok": w["ok"], "rel_pos": d["rel_pos"], "n_tok_full": w["n_full"],
               "fork_t0": t0, "fork_t1": t1, "div_tok": td, "div_how": how,
               "in_range": t1 < len(w["ids"]) and t0 >= 0}
        for mn, S in stats.items():
            st, sr = S[d["wkey"]], S[d["rkey"]]
            T = len(st["lp"])
            if row["in_range"]:
                a, b = max(0, t0 - PAD), min(T, t1 + 1 + PAD); L = b - a
                fm = win_metrics(st, a, b)
                starts = rng.integers(0, max(1, T - L + 1), NRAND)
                rm = [win_metrics(st, s, s + L) for s in starts]
                for q in METRICS:
                    row[f"{mn}_fork_{q}"] = round(fm[q], 4)
                    row[f"{mn}_pct_{q}"] = round(pct(fm[q], [x[q] for x in rm]), 2)
                # (2) first divergent token
                if td < T:
                    act_top1 = bool(st["top1_id"][td] == w["ids"][td])
                    row[f"{mn}_div_p"] = round(float(np.exp(st["lp"][td])), 5)
                    row[f"{mn}_div_alt_mass"] = round(float(1 - st["top1"][td]) if act_top1 else float(st["top1"][td]), 5)
                    row[f"{mn}_div_1mp"] = round(float(1 - np.exp(st["lp"][td])), 5)
                    row[f"{mn}_div_deviates"] = int(not act_top1)
                    row[f"{mn}_div_rank"] = int(st["rank"][td])
                    row[f"{mn}_div_p_pct_in_text"] = round(pct(float(st["lp"][td]), st["lp"]), 2)
                    row[f"{mn}_text_deviate_rate"] = round(float((st["top1_id"] != np.asarray(w["ids"][:T])).mean()), 4)
                # (3) per-text detector
                s, v = sliding(st["ent"]); thr = np.quantile(v, 0.95); fl = s[v >= thr]
                row[f"{mn}_det_hit"] = int(any((fs <= t1) and (fs + W > t0) for fs in fl))
                row[f"{mn}_det_near_share"] = round(float(np.mean([(fs <= t1 + NEAR) and (fs + W > t0 - NEAR) for fs in fl])), 4)
            # (3) paired wrong vs right before first box, first N tokens
            pw = w["box_tok"] if w["box_tok"] is not None else T
            pr = r["box_tok"] if r["box_tok"] is not None else len(sr["lp"])
            N = min(pw, pr, T, len(sr["lp"]))
            row["pair_N"] = N
            for tag, x in (("w", st), ("r", sr)):
                if N >= W:
                    sv = sliding(x["ent"][:N])[1]
                    row[f"{mn}_{tag}_maxwin_ent"] = round(float(sv.max()), 4)
                    row[f"{mn}_{tag}_mean_ent"] = round(float(x["ent"][:N].mean()), 4)
                    row[f"{mn}_{tag}_gflag_per10k"] = round(float((sv >= gthr[mn]).sum() / N * 1e4), 3)
        rows.append(row)
    ok = [x for x in rows if x["in_range"]]
    res = {"n_cases": len(rows), "n_fork_in_30k": len(ok), "n_texts": len(texts),
           "right_ref_graded_ok": sum(x["right_graded_ok"] for x in rows), "wrong_graded_wrong": sum(not x["wrong_graded_ok"] for x in rows),
           "settings": {"maxt": MAXT, "pad": PAD, "n_rand": NRAND, "det_win": W, "det_stride": STRIDE, "near": NEAR,
                        "metric_orientation": "higher = more unsure; neg_min_top1 = -min top-1 prob; max_surp = max -log p",
                        "pct": "percentile of fork window among 200 random equal-length windows of the same text"},
           "global_win_thr95": gthr, "q1_fork_window": {}, "q2_divergent_token": {}, "q3_detector": {}, "q4_base_vs_trained": {}}
    kinds = sorted({x["kind"] for x in ok})
    for mn in stats:
        q1 = {}
        for q in METRICS:
            p = [x[f"{mn}_pct_{q}"] for x in ok]
            cell = {**summ(p), "share_gt80": round(float(np.mean(np.array(p) > 80)), 4) if p else None,
                    "share_gt90": round(float(np.mean(np.array(p) > 90)), 4) if p else None,
                    "fork_value": summ([x[f"{mn}_fork_{q}"] for x in ok]),
                    "by_kind": {k: {**summ([x[f"{mn}_pct_{q}"] for x in ok if x["kind"] == k]),
                                    "share_gt80": round(float(np.mean([x[f"{mn}_pct_{q}"] > 80 for x in ok if x["kind"] == k])), 4)}
                                for k in kinds}}
            q1[q] = cell
        res["q1_fork_window"][mn] = q1
        dv = [x for x in ok if f"{mn}_div_p" in x]
        res["q2_divergent_token"][mn] = {
            "n": len(dv), "how": {h: sum(x["div_how"] == h for x in dv) for h in sorted({x["div_how"] for x in dv})},
            "p_actual": summ([x[f"{mn}_div_p"] for x in dv]), "alt_mass": summ([x[f"{mn}_div_alt_mass"] for x in dv]),
            "one_minus_p_actual": summ([x[f"{mn}_div_1mp"] for x in dv]),
            "share_deviates_from_top1": round(float(np.mean([x[f"{mn}_div_deviates"] for x in dv])), 4) if dv else None,
            "base_rate_deviates_all_tokens": summ([x[f"{mn}_text_deviate_rate"] for x in dv]),
            "rank": summ([x[f"{mn}_div_rank"] for x in dv]),
            "logp_pct_within_text": summ([x[f"{mn}_div_p_pct_in_text"] for x in dv])}
        pairs = [x for x in rows if f"{mn}_w_maxwin_ent" in x]
        res["q3_detector"][mn] = {
            "per_text_top5pct": {"n": len(ok), "recall_fork_in_flagged": round(float(np.mean([x[f"{mn}_det_hit"] for x in ok])), 4),
                                 "precision_flag_within_300": summ([x[f"{mn}_det_near_share"] for x in ok]),
                                 "chance_note": "per-text flags are 5% of windows by construction"},
            "paired_before_first_box_firstN": {
                "n_pairs": len(pairs), "N": summ([x["pair_N"] for x in pairs]),
                "maxwin_ent": paired([x[f"{mn}_w_maxwin_ent"] for x in pairs], [x[f"{mn}_r_maxwin_ent"] for x in pairs]),
                "mean_ent": paired([x[f"{mn}_w_mean_ent"] for x in pairs], [x[f"{mn}_r_mean_ent"] for x in pairs]),
                "global_flag_per10k": {"wrong": summ([x[f"{mn}_w_gflag_per10k"] for x in pairs]),
                                       "right": summ([x[f"{mn}_r_gflag_per10k"] for x in pairs]),
                                       **paired([x[f"{mn}_w_gflag_per10k"] for x in pairs], [x[f"{mn}_r_gflag_per10k"] for x in pairs])}},
            "within_problem_auc_maxwin_ent": _wp_auc(pairs, f"{mn}_w_maxwin_ent", f"{mn}_r_maxwin_ent"),
            "within_problem_auc_mean_ent": _wp_auc(pairs, f"{mn}_w_mean_ent", f"{mn}_r_mean_ent")}
    if {"base", "trained"} <= set(stats):
        res["q4_base_vs_trained"] = {
            "fork_nlp_base_minus_trained": paired([x["base_fork_nlp"] for x in ok], [x["trained_fork_nlp"] for x in ok]),
            "fork_nlp_pct_base_minus_trained": paired([x["base_pct_nlp"] for x in ok], [x["trained_pct_nlp"] for x in ok]),
            "fork_ent_base_minus_trained": paired([x["base_fork_ent"] for x in ok], [x["trained_fork_ent"] for x in ok]),
            "note": "pair_auc_wrong_gt_right here = share of forks where base > trained"}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "result.json").write_text(json.dumps(res, indent=1, default=float))
    keys = list(dict.fromkeys(k for x in rows for k in x))
    with open(out_dir / "per_fork.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
    return res


def _wp_auc(pairs, kw, kr):
    """per problem: wrong values vs right values (each pair cut to its own N), AUC, then mean over problems."""
    by = defaultdict(lambda: ([], {}))
    for x in pairs:
        by[x["k"]][0].append(x[kw]); by[x["k"]][1][x["right"]] = x[kr]
    aucs = []
    for k, (wv, rv) in by.items():
        rv = list(rv.values()); g = [(a > b) + 0.5 * (a == b) for a in wv for b in rv]
        aucs.append(float(np.mean(g)))
    return {"n_problems": len(aucs), "mean_auc": round(float(np.mean(aucs)), 4) if aucs else None,
            "share_problems_auc_gt_.5": round(float(np.mean([a > .5 for a in aucs])), 4) if aucs else None}


def summary_lines(res):
    L = [f"[a261] cases={res['n_cases']} forks_in_30k={res['n_fork_in_30k']} texts={res['n_texts']} "
         f"right_ok={res['right_ref_graded_ok']} wrong_wrong={res['wrong_graded_wrong']}"]
    for mn, q1 in res["q1_fork_window"].items():
        L.append(f"[{mn}] (1) fork pct median: " + " ".join(f"{q}={q1[q].get('median')}(>80:{q1[q]['share_gt80']},>90:{q1[q]['share_gt90']})" for q in METRICS))
        q2 = res["q2_divergent_token"][mn]
        L.append(f"[{mn}] (2) div tok n={q2['n']} p_med={q2['p_actual'].get('median')} alt_mass_med={q2['alt_mass'].get('median')} "
                 f"deviates={q2['share_deviates_from_top1']} (base rate med {q2['base_rate_deviates_all_tokens'].get('median')}) "
                 f"logp_pct_med={q2['logp_pct_within_text'].get('median')}")
        q3 = res["q3_detector"][mn]; pp = q3["paired_before_first_box_firstN"]
        L.append(f"[{mn}] (3) recall={q3['per_text_top5pct']['recall_fork_in_flagged']} prec300_med={q3['per_text_top5pct']['precision_flag_within_300'].get('median')} "
                 f"pairs={pp['n_pairs']} maxwin AUC={pp['maxwin_ent'].get('pair_auc_wrong_gt_right')} p={pp['maxwin_ent'].get('sign_p')} "
                 f"meanent AUC={pp['mean_ent'].get('pair_auc_wrong_gt_right')} p={pp['mean_ent'].get('sign_p')}")
        L.append(f"[{mn}] (3) within-problem AUC maxwin={q3['within_problem_auc_maxwin_ent']['mean_auc']} mean_ent={q3['within_problem_auc_mean_ent']['mean_auc']} "
                 f"flags/10k wrong={pp['global_flag_per10k']['wrong'].get('median')} right={pp['global_flag_per10k']['right'].get('median')}")
    if res["q4_base_vs_trained"]:
        q = res["q4_base_vs_trained"]["fork_nlp_base_minus_trained"]
        L.append(f"(4) fork -logp base-trained n={q.get('n')} mean={q.get('mean_diff')} share base>trained={q.get('pair_auc_wrong_gt_right')} p={q.get('sign_p')}")
    return L


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", type=int, default=0); ap.add_argument("--cpu_tiny", type=int, default=0)
    a = ap.parse_args()
    from transformers import AutoTokenizer  # noqa: PLC0415
    tok = AutoTokenizer.from_pretrained(MODELS["trained"])
    assert tok.encode("x") == AutoTokenizer.from_pretrained(MODELS["base"]).encode("x")
    cases, texts = load_inputs(tok)
    print(f"[a261] cases={len(cases)} unique texts={len(texts)} max_text_tok={max(len(t['ids']) for t in texts.values())}", flush=True)
    for d in cases:
        t0, t1, td, how = locate(d, texts[d["wkey"]], texts[d["rkey"]]); d["_loc"] = (t0, t1, td, how)
    if a.dry or a.cpu_tiny:
        for d in cases[:max(a.dry, a.cpu_tiny)]:
            w = texts[d["wkey"]]; t0, t1, td, how = d["_loc"]
            print(f"--- {d['cid']} {d['k']} {d['kind']} fork tok {t0}-{t1} (n={len(w['ids'])}/{w['n_full']}) div={td} {how} "
                  f"right={d['rkey']} ok={texts[d['rkey']]['ok']}\n excerpt[:80]={d['lang'][:80]!r}\n decoded[:80]="
                  f"{tok.decode(w['ids'][t0:t1 + 1])[:80]!r}\n div_tok={tok.decode(w['ids'][td:td + 3])!r}"
                  f"\n prompt_tail={tok.decode(w['p_ids'])[-80:]!r}", flush=True)
    if a.dry:
        rng = np.random.default_rng(1)
        fake = {mn: {k: {"lp": -rng.exponential(.5, len(t["ids"])), "ent": rng.exponential(.5, len(t["ids"])),
                         "top1": rng.uniform(.3, 1, len(t["ids"])), "rank": rng.integers(0, 3, len(t["ids"])),
                         "top1_id": np.where(rng.uniform(size=len(t["ids"])) < .9, np.asarray(t["ids"]), -1)}
                     for k, t in texts.items()} for mn in MODELS}
        res = analyse(cases, texts, fake, OUT / "dry")
        print("\n".join(summary_lines(res)) + "\n[a261] dry ok (synthetic stats) ->", OUT / "dry", flush=True)
        return
    import torch  # noqa: PLC0415
    from transformers import AutoModelForCausalLM  # noqa: PLC0415
    dev = "cuda" if (torch.cuda.is_available() and not a.cpu_tiny) else "cpu"
    stats = {}
    for mn, path in MODELS.items():
        if a.cpu_tiny and mn != "trained":
            continue
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
        tdir = OUT / "tok" / mn; tdir.mkdir(parents=True, exist_ok=True); stats[mn] = {}
        keys = list(texts)[:a.cpu_tiny] if a.cpu_tiny else list(texts)
        for n, k in enumerate(keys):
            fp = tdir / (k.replace("|", "__") + ".npz")
            if fp.exists() and not a.cpu_tiny:
                stats[mn][k] = dict(np.load(fp)); continue
            st = forward_stats(model, texts[k], dev, maxt=256 if a.cpu_tiny else MAXT)
            if a.cpu_tiny:
                ids = texts[k]["ids"][:256]
                print(f"[a261 cpu] {k} n={len(st['lp'])} mean -logp={-st['lp'].mean():.3f} mean ent={st['ent'].mean():.3f} "
                      f"top1==actual {np.mean(st['top1_id'] == np.asarray(ids)):.3f} rank0 {np.mean(st['rank'] == 0):.3f}", flush=True)
                continue
            np.savez(fp, **st); stats[mn][k] = st
            if n % 10 == 0:
                print(f"[a261] {mn} {n}/{len(keys)} {k} T={len(st['lp'])} -logp={-st['lp'].mean():.3f} ent={st['ent'].mean():.3f}", flush=True)
        del model; torch.cuda.empty_cache() if dev == "cuda" else None
    if a.cpu_tiny:
        print("[a261] cpu_tiny ok", flush=True); return
    res = analyse(cases, texts, stats, OUT)
    print("[a261] done ->", OUT / "result.json", flush=True)
    print("\n".join(["===== a261 run summary ====="] + summary_lines(res)), flush=True)


if __name__ == "__main__":
    main()
