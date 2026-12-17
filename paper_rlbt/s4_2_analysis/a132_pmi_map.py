"""a132 (10-29, HF forward): where does the run model flatten its distribution - at tokens that lean on the first attempt?
Rows = the run's test answers (eval/<run>_<aime24|aime25|hmmt25>/texts.jsonl), <= PER per problem, with a first \\boxed and a window >= 50 tokens.
Window = text after the first \\boxed up to the last \\boxed (or 2,048 tokens). Two contexts built with turn1_prompt, SAME continuation token ids:
  full  = prompt(problem) + text up to the first \\boxed + window        blind = prompt(problem) + window
PMI_t = log p_base(y_t|full) - log p_base(y_t|blind). With the full context, RUN vs frozen BASE: entropy, top-1 prob, JS(run, base), dH = H_run - H_base,
dlogp = log p_run(y_t) - log p_base(y_t). Key statistic: corr over tokens of PMI with dH and with dlogp; dH in top vs bottom PMI decile.
usage: a132_pmi_map.py RUN [--per 4] [--dry 2]   -> eval/a132_pmi/<RUN>.json   (--dry N: build N rows, print contexts, no GPU)
11-06: also eval/a132_pmi/<RUN>.npz = per-token pid, pmi (base), pmi_run (same PMI under RUN), dH, dlogp, H_base, cls (0 boundary = first 3 tokens; off = token offset after the first \\boxed; pre_off/pre_dH/pre_pid = the 1,024 tokens before it, 1 copy = >= half of its chars
inside a 12-char string of the first attempt, 2 confirm / 3 reopen = tab:words caption word lists within +-12 chars, 4 other), and by_class in the json."""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import argparse, json, os, re, sys

sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO))
from mc.context import turn1_prompt  # noqa: E402
from mc.grade import boxed_spans  # noqa: E402

E = (_ROOT + "/scratch/eval")
BASE = (_ROOT + "/scratch/models/Qwen3-4B-Instruct-2507")
BASE_RUN = os.environ.get("RLBT_BASE_RUN", "fbb_I4base_init_step0")   # the untrained model's answers with the public prompt; old plain-prompt runs: rl_base
DEV = os.environ.get("A132_DEV", "cuda")
BENCH = ("aime24", "aime25", "hmmt25")
PRE_N = 1024   # 11-06: pre_* = the last 1,024 tokens before the first \\boxed (positions -1024..-1)
CONFIRM = re.compile(r"\b(yes|correct|consistent|confirm|matches|verified|indeed)\b", re.I)       # = tab:words caption lists
REOPEN = re.compile(r"\b(wait|actually|hmm|alternatively|recompute|let me check|another approach)\b", re.I)
CLS = ("boundary", "copy", "confirm", "reopen", "other"); NGRAM = 12


def classes(first, wtext, offs):
    """per window token: 0 boundary | 1 copy | 2 confirm | 3 reopen | 4 other (a135's copy rule; word lists of tab:words)"""
    grams = {first[i:i + NGRAM] for i in range(max(0, len(first) - NGRAM + 1))}
    cov = [False] * len(wtext)
    for c in range(max(0, len(wtext) - NGRAM + 1)):
        g = wtext[c:c + NGRAM]
        if g.strip() and g in grams:
            cov[c:c + NGRAM] = [True] * NGRAM
    out = []
    for i, (st, en) in enumerate(offs):
        t = wtext[st:en]; ctx = wtext[max(0, st - 12):en + 12]
        if i < 3: out.append(0)
        elif en > st and sum(cov[st:en]) * 2 >= (en - st) and t.strip(): out.append(1)
        elif t.strip() and any(m.start() < en - max(0, st - 12) and m.end() > st - max(0, st - 12) for m in CONFIRM.finditer(ctx)): out.append(2)
        elif t.strip() and any(m.start() < en - max(0, st - 12) and m.end() > st - max(0, st - 12) for m in REOPEN.finditer(ctx)): out.append(3)
        else: out.append(4)
    return out


def model_path(run):
    """Model folder of an evaluated run. A run without its record stops here: falling back to the base model would show "no change"."""
    p = f"{E}/{run}_aime24/meta.json"
    if run in ("rl_base", BASE_RUN):
        return BASE
    if not os.path.exists(p):
        sys.exit(f"[analysis] {p} is missing: evaluate {run} again with its answers kept")
    return json.load(open(p))["model_path"]


def variant(run):
    """Prompt of an evaluated run, from its folder tag (bb = public base_boxed prompt)."""
    return "base_boxed" if re.match(r"f\d*bb", run) else "plain"


def same_prompt(run):
    if variant(run) != variant(BASE_RUN):
        sys.exit(f"[analysis] {run} and {BASE_RUN} were evaluated with different prompts; set RLBT_BASE_RUN")


def answers(run):
    """All test answers of RUN: dicts pid, problem, gold, text (problem text via the dataset of a run that has a meta.json)."""
    from mc.rollout import load_problems
    for b in BENCH:
        ref = next(r for r in (run, "f_Tdecay_s3_step20") if os.path.exists(f"{E}/{r}_{b}/meta.json"))
        probs = load_problems(json.load(open(f"{E}/{ref}_{b}/meta.json"))["dataset"])
        for ln in open(f"{E}/{run}_{b}/texts.jsonl"):
            r = json.loads(ln); i = int(r["problem_id"])
            yield dict(pid=f"{b}:{i}", problem=probs[i]["problem"], gold=str(r["gold"]), text=str(r.get("text") or ""))


def rows_of(run, tok, per, win=2048, min_win=50):
    out, cnt = [], {}
    for a in answers(run):
        sp = boxed_spans(a["text"])
        if not sp or cnt.get(a["pid"], 0) >= per:
            continue
        a0 = sp[0][2]; end = sp[-1][2] if len(sp) > 1 else len(a["text"])
        enc = tok(a["text"][a0:end], add_special_tokens=False, return_offsets_mapping=True)
        cont = enc["input_ids"][:win]
        if len(cont) < min_win:
            continue
        cnt[a["pid"]] = cnt.get(a["pid"], 0) + 1
        head = turn1_prompt(tok, a["problem"], variant(run))
        pn = tok(a["text"][:sp[0][1]], add_special_tokens=False)["input_ids"][-8192:]      # first attempt (text before the first \\boxed), its LAST 8,192 tokens (11-06; was the first 4,096)
        out.append(dict(pid=a["pid"], cont=cont, pre=tok(head, add_special_tokens=False)["input_ids"] + pn, npre=len(pn), full=tok(head + a["text"][:a0], add_special_tokens=False)["input_ids"],
                        blind=tok(head, add_special_tokens=False)["input_ids"], cls=classes(a["text"][:sp[0][1]], a["text"][a0:end], enc["offset_mapping"][:win])))
    return out


def window_lp(model, ids, n, chunk=256):
    """Yield (log-softmax chunk fp32 [c, V], target ids) for the last n positions of ids (predicting the window tokens)."""
    import torch
    with torch.no_grad():
        h = model.model(torch.tensor([ids], device=DEV), use_cache=False).last_hidden_state[0, len(ids) - n - 1: len(ids) - 1]
        for s in range(0, n, chunk):
            yield torch.log_softmax(model.lm_head(h[s:s + chunk]).float(), -1), torch.tensor(ids[len(ids) - n + s: len(ids) - n + s + chunk], device=DEV)


def token_stats(rows, run_path):
    import torch
    from transformers import AutoModelForCausalLM
    load = lambda p: AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16).to(DEV).eval()
    base = load(BASE); run = base if run_path == BASE else load(run_path)
    cols = {k: [] for k in ("pos", "pmi", "pmi_run", "H_run", "H_base", "top_run", "top_base", "js", "dlogp", "cls", "row")}
    pre = {k: [] for k in ("pos", "H_run", "H_base", "top_run", "top_base", "row")}      # pre_*: tokens of the first attempt, prompt(problem) context only
    for r in rows:
        if r["npre"] >= 50:
            n = min(r["npre"], PRE_N); pre["pos"].append(torch.arange(-n, 0)); pre["row"].append(torch.full((n,), rows.index(r), dtype=torch.int32))   # offset from the first \\boxed
            for (bf, _), (rf, _) in zip(window_lp(base, r["pre"], n), window_lp(run, r["pre"], n)):
                pb, pr = bf.exp(), rf.exp()
                for k, v in dict(H_run=-(pr * rf).sum(1), H_base=-(pb * bf).sum(1), top_run=pr.max(1).values, top_base=pb.max(1).values).items():
                    pre[k].append(v.float().cpu())
        n = len(r["cont"]); cols["pos"].append(torch.arange(n)); cols["cls"].append(torch.tensor(r["cls"][:n], dtype=torch.int8)); cols["row"].append(torch.full((n,), rows.index(r), dtype=torch.int32))
        for (bf, tgt), (bb, _), (rf, _), (rb, _) in zip(window_lp(base, r["full"] + r["cont"], n), window_lp(base, r["blind"] + r["cont"], n),
                                                        window_lp(run, r["full"] + r["cont"], n), window_lp(run, r["blind"] + r["cont"], n)):
            t = tgt[:, None]; lb, lr = bf.gather(1, t)[:, 0], rf.gather(1, t)[:, 0]
            pb, pr = bf.exp(), rf.exp(); lm = ((pb + pr) / 2).clamp_min(1e-30).log()
            for k, v in dict(pmi=lb - bb.gather(1, t)[:, 0], pmi_run=lr - rb.gather(1, t)[:, 0], H_run=-(pr * rf).sum(1), H_base=-(pb * bf).sum(1), top_run=pr.max(1).values,
                             top_base=pb.max(1).values, js=0.5 * (pr * (rf - lm)).sum(1) + 0.5 * (pb * (bf - lm)).sum(1), dlogp=lr - lb).items():
                cols[k].append(v.float().cpu())
    return {k: torch.cat(v).numpy() for k, v in cols.items()}, {k: torch.cat(v).numpy() for k, v in pre.items() if v}


def summarize_pre(p):
    """pre_*: mean entropy / top-1 prob of RUN vs BASE on the first attempt (same text, base-vs-run), overall and per relative-position decile."""
    import numpy as np
    if not p:
        return {}
    dec = np.minimum(((p["pos"] + PRE_N) * 10 // PRE_N).astype(int), 9); m = {k: float(v.mean()) for k, v in p.items() if k not in ("pos", "row")}
    return {"pre_n_tokens": int(len(dec)), **{"pre_" + k + "_mean": v for k, v in m.items()}, "pre_dH_mean": m["H_run"] - m["H_base"],
            "pre_by_position_decile": [{k: float(v[dec == d].mean()) if (dec == d).any() else None for k, v in p.items() if k not in ("pos", "row")} for d in range(10)]}


def summarize(c):
    import numpy as np
    dH = c["H_run"] - c["H_base"]; rk = lambda x: np.argsort(np.argsort(x))
    corr = lambda a, b, f=lambda x: x: float(np.corrcoef(f(a), f(b))[0, 1])
    q = np.quantile(c["pmi"], [.1, .9]); lo, hi = c["pmi"] <= q[0], c["pmi"] >= q[1]
    dec = np.minimum((c["pos"] * 10 // 2048).astype(int), 9)
    return dict(n_tokens=int(len(dH)), pmi_mean=float(c["pmi"].mean()), dH_mean=float(dH.mean()), dlogp_mean=float(c["dlogp"].mean()),
                corr_pmi_dH=corr(c["pmi"], dH), corr_pmi_dlogp=corr(c["pmi"], c["dlogp"]), spearman_pmi_dH=corr(c["pmi"], dH, rk),
                spearman_pmi_dlogp=corr(c["pmi"], c["dlogp"], rk), corr_pmi_js=corr(c["pmi"], c["js"]),
                dH_top_pmi_decile=float(dH[hi].mean()), dH_bottom_pmi_decile=float(dH[lo].mean()), pmi_top_cut=float(q[1]), pmi_bottom_cut=float(q[0]),
                dlogp_top_pmi_decile=float(c["dlogp"][hi].mean()), dlogp_bottom_pmi_decile=float(c["dlogp"][lo].mean()),
                by_position_decile=[{k: float(v[dec == d].mean()) for k, v in {**c, "dH": dH}.items() if k not in ("pos", "cls", "row")} for d in range(10)],
                by_class={CLS[k]: dict(n=int((c["cls"] == k).sum()), pmi=float(c["pmi"][c["cls"] == k].mean()), pmi_run=float(c["pmi_run"][c["cls"] == k].mean()), dH=float(dH[c["cls"] == k].mean()),
                                       dlogp=float(c["dlogp"][c["cls"] == k].mean())) for k in range(5) if (c["cls"] == k).any()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--per", type=int, default=4); ap.add_argument("--dry", type=int, default=0)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE)
    texts_of = os.environ.get("A132_TEXTS") or a.run   # 11-06: score another run's texts (e.g. rl_base) under this run's model
    rows = rows_of(texts_of, tok, a.per)
    if a.dry:
        for r in rows[:a.dry]:
            print(f"--- {r['pid']} window {len(r['cont'])} tok | full {len(r['full'])} blind {len(r['blind'])}\nFULL tail+cont:\n{tok.decode(r['full'][-60:])}<<|>>{tok.decode(r['cont'][:60])}\n"
                  f"BLIND tail+cont:\n{tok.decode(r['blind'][-60:])}<<|>>{tok.decode(r['cont'][:60])}")
        sys.exit(f"dry run: {len(rows)} rows for {a.run}")
    c, pre = token_stats(rows, model_path(a.run))
    res = {**summarize(c), **summarize_pre(pre)}
    res.update(run=a.run, n_rows=len(rows), model=model_path(a.run))
    tag = a.run if texts_of == a.run else f"{a.run}__on_{texts_of}"
    os.makedirs(f"{E}/a132_pmi", exist_ok=True); json.dump(res, open(f"{E}/a132_pmi/{tag}.json", "w"), indent=1)
    import numpy as np
    np.savez_compressed(f"{E}/a132_pmi/{tag}.npz", pid=np.array([r["pid"] for r in rows])[c["row"]], pmi=c["pmi"].astype(np.float32), pmi_run=c["pmi_run"].astype(np.float32),
                        dH=(c["H_run"] - c["H_base"]).astype(np.float32), dlogp=c["dlogp"].astype(np.float32), H_base=c["H_base"].astype(np.float32), cls=c["cls"], off=c["pos"].astype(np.int16),
                        pre_pid=np.array([r["pid"] for r in rows])[pre["row"]] if len(pre) else np.array([]), pre_off=pre["pos"].astype(np.int16) if len(pre) else np.array([]),
                        pre_dH=(pre["H_run"] - pre["H_base"]).astype(np.float32) if len(pre) else np.array([]))
    print("[a132]", a.run, {k: round(v, 4) if isinstance(v, float) else v for k, v in res.items() if not isinstance(v, (list, str))}, flush=True)
