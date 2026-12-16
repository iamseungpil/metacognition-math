# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a139_behaviour.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""a139: behaviour analysis of existing eval outputs (CPU only). Writes data_behaviour_1030.json."""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import sys, json, re, os, random, collections
sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO))
import numpy as np
from mc.grade import grade_answer, boxed_spans, boxed_answer, revision_zone

E = (_ROOT + "/scratch/eval")
BENCH = ["aime24", "aime25", "hmmt25"]
RUNS = os.environ["A139_RUNS"].split() if os.environ.get("A139_RUNS") else [
        "rl_base", "f_hedgeC_s3_step20", "f_hedgeC_s5_step20", "f_TdecayS_s3_step20", "f_TdecayEB_s3_step20",
        "f_TdecayB_s3_step20", "rl_sft_pair_s3", "f_pairshr_s3_step92", "f_pub_sdpo_s3_step20",
        "f_pub_sdpo_s3_step60", "f_pub_rlsd_s3_step20"]          # env A139_RUNS (space separated) / A139_REF / A139_OUT override (a145)
REF = os.environ.get("A139_REF", "f_TdecayB_s3_step20")
PAT = {
    "wait": r"\bwait\b", "let me check": r"let me (?:double[- ]?)?check", "verify": r"\bverif(?:y|ied|ies|ication|ying)\b",
    "re-check": r"\bre-?check", "actually": r"\bactually\b", "hmm": r"\bhmm+\b", "however": r"\bhowever\b",
    "alternatively": r"\balternatively\b", "mistake": r"\bmistake", "reconsider": r"\breconsider",
}
PATC = {k: re.compile(v, re.I) for k, v in PAT.items()}
KS = [1, 2, 4, 8, 16]
_gc = {}
def ok(a, g):
    if not a: return False
    k = (a, g)
    if k not in _gc:
        try: _gc[k] = bool(grade_answer(a, g))
        except Exception: _gc[k] = False
    return _gc[k]
def canon(a):
    return re.sub(r"\s+", "", (a or "").replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\\!", "").replace("\\,", "").replace("^\\circ", "").replace("^{\\circ}", ""))

def load(run):
    rows = []
    for b in BENCH:
        p = f"{E}/{run}_{b}/texts.jsonl"
        if not os.path.exists(p): return None
        for ln in open(p):
            r = json.loads(ln); r["bench"] = b; r["pid"] = f"{b}:{r['problem_id']}"; rows.append(r)
    return rows

def analyse_rows(rows):
    n = len(rows); o = {"n": n}
    ntok = np.array([r["n_tok"] for r in rows], float)
    fin = []; fst = []; nb = []; pos = []; posshare = []; tailtok = []
    cnt = {s: collections.Counter() for s in ("before", "after")}; toks = {"before": 0.0, "after": 0.0}
    w2r = r2w = rev = multi = 0; nobox = 0; mism = 0
    for r in rows:
        t = r["text"]; g = str(r["gold"]); sp = boxed_spans(t); nb.append(len(sp))
        la = sp[-1][0] if sp else None; fa = sp[0][0] if sp else None
        if (la or "") != str(r.get("final_answer") or ""): mism += 1
        f_ok = ok(la, g); s_ok = ok(fa, g); fin.append(f_ok); fst.append(s_ok)
        if not sp: nobox += 1
        if len(sp) >= 2:
            multi += 1
            rz = revision_zone(t); rev += bool(rz["revised"])
            w2r += (not s_ok) and f_ok; r2w += s_ok and (not f_ok)
        if sp:
            cpos = sp[0][2]; share = cpos / max(len(t), 1); posshare.append(share); pos.append(share * r["n_tok"])
            tailtok.append((1 - share) * r["n_tok"])
            b_txt, a_txt = t[:cpos], t[cpos:]
            tb = share * r["n_tok"]; ta = r["n_tok"] - tb
            toks["before"] += tb; toks["after"] += ta
            for k, c in PATC.items():
                cnt["before"][k] += len(c.findall(b_txt)); cnt["after"][k] += len(c.findall(a_txt))
    fin = np.array(fin); fst = np.array(fst); nb = np.array(nb)
    o.update(acc=fin.mean(), first_acc=fst.mean(), mean_tok=ntok.mean(), trunc=float(np.mean([r["truncated"] for r in rows])),
             nobox=nobox, nobox_rate=nobox / n, multi=multi, multi_rate=multi / n, revised=rev, revised_rate_of_multi=rev / multi if multi else None,
             w2r=int(w2r), r2w=int(r2w), net_gain_from_revision=(w2r - r2w) / n, final_minus_first=fin.mean() - fst.mean(),
             boxes_mean=nb.mean(), boxes_median=float(np.median(nb)), boxes_p90=float(np.percentile(nb,90)), acc_given_box=float(fin[nb>0].mean()) if (nb>0).any() else None, first_acc_given_box=float(fst[nb>0].mean()) if (nb>0).any() else None, acc_nontrunc=float(fin[np.array([r['truncated'] for r in rows])==0].mean()), boxes_1_share=float((nb==1).mean()), boxes_2to5_share=float(((nb>=2)&(nb<=5)).mean()), boxes_gt5_share=float((nb>5).mean()), boxes_ge2_share=(nb >= 2).mean(), boxes_mean_among_boxed=nb[nb > 0].mean() if (nb > 0).any() else None,
             final_answer_field_mismatch=mism)
    o["first_box_pos_share_median"] = float(np.median(posshare)); o["first_box_pos_share_mean"] = float(np.mean(posshare))
    o["first_box_pos_tok_median"] = float(np.median(pos)); o["first_box_pos_tok_mean"] = float(np.mean(pos))
    o["tail_tok_after_first_box_mean"] = float(np.mean(tailtok)); o["tail_tok_after_first_box_median"] = float(np.median(tailtok))
    o["tok_before_sum"] = toks["before"]; o["tok_after_sum"] = toks["after"]
    for s in ("before", "after"):
        o[f"recheck_{s}_per1k"] = {k: 1000 * cnt[s][k] / toks[s] for k in PAT}
        o[f"recheck_{s}_total_per1k"] = 1000 * sum(cnt[s].values()) / toks[s]
        o[f"recheck_{s}_counts"] = dict(cnt[s])
    return o, fin, fst

def per_problem(rows, key="acc"):
    d = collections.defaultdict(list)
    for r in rows:
        g = str(r["gold"]); sp = boxed_spans(r["text"])
        a = (sp[-1][0] if sp else None) if key == "acc" else (sp[0][0] if sp else None)
        d[r["pid"]].append(ok(a, g))
    return d

def maj_curve(rows, reps=1000):
    byp = collections.defaultdict(list)
    for r in rows:
        sp = boxed_spans(r["text"]); byp[r["pid"]].append((canon(sp[-1][0]) if sp else "", sp[-1][0] if sp else "", str(r["gold"])))
    out = {}
    mt = float(np.mean([r["n_tok"] for r in rows]))
    for k in KS:
        rng = random.Random(0); accs = []
        for _ in range(1 if k == 16 else reps):
            s = 0
            for p, L in byp.items():
                pick = L if k == 16 else rng.sample(L, k)
                c = collections.Counter(x[0] for x in pick if x[0])
                if not c: continue
                top = c.most_common(1)[0][0]  # ties -> first encountered
                rep = next(x[1] for x in pick if x[0] == top)
                s += ok(rep, pick[0][2])
            accs.append(s / len(byp))
        out[k] = {"acc": float(np.mean(accs)), "tok_per_problem": k * mt}
    return out

def boot(a, b, B=10000, seed=0):
    # a,b: arrays over problems; diff = a-b
    d = a - b; rng = np.random.default_rng(seed); n = len(d)
    idx = rng.integers(0, n, (B, n)); m = d[idx].mean(1)
    return {"diff": float(d.mean()), "lo": float(np.percentile(m, 2.5)), "hi": float(np.percentile(m, 97.5)),
            "wins": int((d > 0).sum()), "losses": int((d < 0).sum()), "ties": int((d == 0).sum())}

res = {"runs": {}, "missing": [], "bench": BENCH, "patterns": PAT, "ref": REF}
data = {}
for run in RUNS:
    rows = load(run)
    if rows is None:
        res["missing"].append(run); print("MISSING", run); continue
    data[run] = rows
    pooled, _, _ = analyse_rows(rows)
    perb = {b: analyse_rows([r for r in rows if r["bench"] == b])[0] for b in BENCH}
    pooled["maj"] = maj_curve(rows)
    res["runs"][run] = {"pooled": pooled, "per_bench": perb}
    print(run, f"acc {pooled['acc']:.4f} first {pooled['first_acc']:.4f} tok {pooled['mean_tok']:.0f}", flush=True)

# bootstrap vs ref
pa = {r: per_problem(data[r], "acc") for r in data}; pf = {r: per_problem(data[r], "first") for r in data}
pids = sorted(pa[REF]); vec = lambda d, r: np.array([np.mean(d[r][p]) for p in pids])
res["bootstrap"] = {}
for r in data:
    if r == REF: continue
    res["bootstrap"][r] = {"final": boot(vec(pa, REF), vec(pa, r)), "first": boot(vec(pf, REF), vec(pf, r)),
                           "final_per_bench": {b: boot(np.array([np.mean(pa[REF][p]) for p in pids if p.startswith(b)]),
                                                       np.array([np.mean(pa[r][p]) for p in pids if p.startswith(b)])) for b in BENCH}}
res["n_problems"] = len(pids)
json.dump(res, open(os.environ.get("A139_OUT", (_REPO + "/paper/figures/data_behaviour_1030.json")), "w"), indent=1, default=float)
print("done; missing:", res["missing"])
