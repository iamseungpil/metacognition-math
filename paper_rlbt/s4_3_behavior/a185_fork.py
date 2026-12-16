# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a185_fork.py (2026-11-09); only path lines differ (tests/check_copies.py).
r"""a185 (11-07, item 1): fork probability shift - right after the first \boxed answer, where does each model put its next-token mass?
Texts = the base model's test solutions (eval/rl_base_{aime24,aime25,hmmt25}/texts.jsonl), ALL that have a first \boxed (same text for every model).
Ids (a132 rendering): head = turn1_prompt(problem, "plain"); a0 = end of the first \boxed{..}; full = tok(head + text[:a0]);
  cont = tok(text[a0:]) + [<|im_end|>] (the response ends there). Position k = 0..K-1 is the distribution of cont[k] given cont[:k]; valid while k < len(cont).
Distributions at each position (one forward per row and model, lm_head only on the K query positions, fp32 softmax over the full vocabulary):
  base   = base(full + cont[:k])          teacher = base(head + cont[:k])  (= a132's blind context: problem only, first attempt hidden; RLBT's teacher)
  RLBT / RLRT / GRPO first-attempt = run(full + cont[:k]), each at its validation-chosen step (a132.model_path).
Token classes over the WHOLE vocabulary (so class mass is exact; the top-64 mass is reported for reference), first match wins:
  end     = <|im_end|>, <|endoftext|>
  restate = the token that starts writing the row's first answer X again: first token of tok(X) and of tok(" " + X) if it has a letter/digit (digits are split, so "2"
            for 204; any number with the same first digit counts too - token-level approximation)
  confirm = single-token words of a132's confirm list (yes correct consistent confirm matches verified indeed; any case, leading space ok)
  reopen  = single-token words of a132's reopen list + "but" (wait actually hmm alternatively recompute but); multi-token words (recompute, "let me check",
            "another approach") are left out: their first pieces ("re", "Let", "Another") are ambiguous at one token. reopen_but is reported apart.
  other   = everything else; other_format (part of other) = tokens that are only whitespace / $ \ [ ] ( ) { } . , : ; * - # | `.
Also "first_content" = the first position whose TEXT token (base solution) is not a format token (the fork itself; <|im_end|> counts), and
"mean_over_positions" = mean over the valid positions of a solution. Statistic: per problem, mean over its solutions (wrong-first / right-first / all, first answer graded vs gold by mc.grade); mean over problems with
bootstrap 95% CI over problems (2,000, seed 0); paired diff (model - base) per problem.
usage: a185_fork.py [--validate] [--k 8] [--limit N] [--dev cuda]  -> eval/a185_fork/{rows.npz,validate.json} and paper/figures/data_1105/fork_shift.json"""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import argparse, json, os, re, sys

sys.path.insert(0, os.environ.get("RLBT_S42", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../s4_2_analysis")))
sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO))
import numpy as np  # noqa: E402
import a132_pmi_map as A  # noqa: E402
from mc.grade import boxed_spans, grade_answer  # noqa: E402

OUT = os.environ.get("RLBT_OUT_DIR", f"{A.E}/a185_fork")
FIG = (_REPO + "/paper/figures/data_1105/fork_shift.json")
RUNS = {"RLBT": "f_TdecayB0_s3_step20", "RLRT": "f_pub_rlrt_s3_step60", "GRPO first-attempt": "f_Ctrl0_s3_step100"}
CLS = ("end", "restate", "confirm", "reopen", "other")
CONFIRM = {"yes", "correct", "consistent", "confirm", "matches", "verified", "indeed"}          # a132 CONFIRM (single words)
REOPEN = {"wait", "actually", "hmm", "alternatively", "recompute", "but"}                      # a132 REOPEN single words + "but"
FMT = re.compile(r"^[\s$\\\[\](){}.,:;*\-#|`]*$")


def vocab_classes(tok):
    """Static class per vocabulary id: 0 end, 2 confirm, 3 reopen, 4 other; plus format / but masks (restate is per row)."""
    V = len(tok); W = V + 1024                                                                # padded past the model's lm_head size (151,936); unused ids = other
    cls = np.full(W, 4, np.int8); fmt = np.zeros(W, bool); but = np.zeros(W, bool)
    for i in range(V):
        t = tok.decode([i]); w = t.strip()
        if re.fullmatch(r"[A-Za-z]+", w):
            lw = w.lower()
            if lw in CONFIRM: cls[i] = 2
            elif lw in REOPEN: cls[i] = 3; but[i] = lw == "but"
        elif FMT.match(t):
            fmt[i] = True
    for e in (tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")):
        cls[e] = 0; fmt[e] = False
    return cls, fmt, but


def restate_ids(tok, x):
    """The token that would START writing X again: the first token of tok(X) and of tok(" " + X), kept only if it has a letter or digit
    (Qwen splits digits, so for 204 this is "2"; for \\dfrac.. it is "\\d"; " \\" alone is dropped)."""
    out = {tok(v, add_special_tokens=False)["input_ids"][0] for v in (x, " " + x) if x}
    return sorted(i for i in out if re.search(r"[A-Za-z0-9]", tok.decode([i])))


def build_rows(tok, k, limit=0):
    end = tok.convert_tokens_to_ids("<|im_end|>"); rows, cnt = [], dict(texts=0, no_box=0)
    for a in A.answers("rl_base"):
        cnt["texts"] += 1; sp = boxed_spans(a["text"])
        if not sp:
            cnt["no_box"] += 1; continue
        a0 = sp[0][2]; head = A.turn1_prompt(tok, a["problem"], "plain")
        hid = tok(head, add_special_tokens=False)["input_ids"]
        full = tok(head + a["text"][:a0], add_special_tokens=False)["input_ids"]
        assert full[:len(hid)] == hid
        cont = tok(a["text"][a0:], add_special_tokens=False)["input_ids"] + [end]
        rows.append(dict(pid=a["pid"], group="right" if grade_answer(sp[0][0], a["gold"]) else "wrong", X=sp[0][0], gold=a["gold"], head=hid, full=full,
                         cont=cont[:k], nval=min(k, len(cont)), rid=restate_ids(tok, sp[0][0])))
        if limit and len(rows) >= limit:
            break
    return rows, cnt


def masses(model, ctx, cont, nval, rid, vc, dev):
    """Class masses [nval, 7] = end, restate, confirm, reopen, other, other_format, reopen_but (+ top-64 mass, top-1 id) for positions 0..nval-1."""
    import torch
    ids = ctx + cont[:nval - 1]; P = len(ctx)
    with torch.no_grad():
        h = model.model(torch.tensor([ids], device=dev), use_cache=False).last_hidden_state[0, P - 1:P - 1 + nval]
        p = torch.softmax(model.lm_head(h).float(), -1)                                   # [nval, V]
    return class_sum(p, rid, vc)


def class_sum(p, rid, vc):
    import torch
    cls, fmt, but = vc; V = p.shape[1]
    assert cls.shape[0] >= V
    c = cls[:V].clone(); r = torch.tensor(rid, dtype=torch.long, device=c.device)
    r = r[r < V]; c[r[c[r] != 0]] = 1                                                          # first match: end > restate > confirm > reopen > other
    m = torch.zeros(p.shape[0], 5, device=p.device).index_add_(1, c.long(), p)
    of = (p * (fmt[:V] & (c == 4)).float()).sum(1); ob = (p * (but[:V] & (c == 3)).float()).sum(1)
    top = p.topk(64, -1)
    return torch.cat([m, of[:, None], ob[:, None], top.values.sum(1, keepdim=True), top.indices[:, :1].float()], 1).cpu().numpy()   # [nval, 9]


def load(path, dev):
    import torch
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(dev).eval()


def validate(rows, tok, vc, dev):
    """1 problem (first wrong-first row with >= 4 valid positions): the script's masses vs a direct full-logits forward per position (model(ids).logits[-1])."""
    import torch
    r = next(x for x in rows if x["group"] == "wrong" and x["nval"] >= 4)
    m = load(A.BASE, dev); got = masses(m, r["full"], r["cont"], r["nval"], r["rid"], vc, dev); ref, tops = [], []
    with torch.no_grad():
        for k in range(r["nval"]):
            lg = m(torch.tensor([r["full"] + r["cont"][:k]], device=dev), use_cache=False).logits[0, -1].float()
            p = torch.softmax(lg, -1)[None]; ref.append(class_sum(p, r["rid"], vc)[0])
            tops.append([(tok.decode([int(i)]), round(float(v), 4)) for v, i in zip(*p[0].topk(5))])
    ref = np.stack(ref); d = float(np.abs(got[:, :8] - ref[:, :8]).max())
    res = dict(pid=r["pid"], group=r["group"], X=r["X"], gold=r["gold"], restate_tokens=[tok.decode([i]) for i in r["rid"]], cont=[tok.decode([i]) for i in r["cont"]],
               script=got[:, :7].round(4).tolist(), direct=ref[:, :7].round(4).tolist(), max_abs_diff=d, top1_same=bool((got[:, 8] == ref[:, 8]).all()),
               class_sum_maxdev=float(np.abs(got[:, :5].sum(1) - 1).max()), direct_top5=tops)
    res["pass"] = bool(d < 2e-3 and res["top1_same"] and res["class_sum_maxdev"] < 1e-3)
    return res


def boot(x, B=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return dict(mean=None, lo=None, hi=None, n=0)
    bs = x[np.random.default_rng(seed).integers(0, len(x), (B, len(x)))].mean(1)
    return dict(mean=float(x.mean()), lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)), n=int(len(x)))


def summarize(rows, M, k):
    """M[dist] = [nrow, k, 9] (nan beyond nval). Per group / position / class: mean over problems of per-problem means, CI, paired diff vs base."""
    names = ["end", "restate", "confirm", "reopen", "other", "other_format", "reopen_but", "top64_mass"]
    out = {}
    for g in ("wrong", "right", "all"):
        ix = [i for i, r in enumerate(rows) if g == "all" or r["group"] == g]
        pids = sorted({rows[i]["pid"] for i in ix}); d = {}
        prow = {p: [i for i in ix if rows[i]["pid"] == p] for p in pids}
        for dist in M:
            per = {}
            for pos in list(range(k)) + ["mean_over_positions", "first_content"]:
                cell = {}
                for c, cn in enumerate(names):
                    def prob_mean(X):
                        v = []
                        for p in pids:
                            rr = prow[p]
                            if pos == "first_content":                                   # the first position whose text token is not format (the fork itself)
                                a = np.array([X[i, rows[i]["fork"], c] for i in rr if rows[i]["fork"] >= 0])
                            else:
                                a = X[rr, :, c] if pos == "mean_over_positions" else X[rr, pos, c]
                            a = a[~np.isnan(a)]
                            if len(a): v.append(a.mean())
                            else: v.append(np.nan)
                        return np.array(v)
                    x = prob_mean(M[dist]); cell[cn] = boot(x[~np.isnan(x)])
                    if dist != "base":
                        y = x - prob_mean(M["base"]); cell[cn + "_minus_base"] = boot(y[~np.isnan(y)])
                per[str(pos)] = cell
            d[dist] = per
        d["n_problems"], d["n_solutions"] = len(pids), len(ix)
        d["n_solutions_valid_by_position"] = [int(sum(rows[i]["nval"] > pos for i in ix)) for pos in range(k)]
        d["n_solutions_with_first_content"] = int(sum(rows[i]["fork"] >= 0 for i in ix))
        out[g] = d
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--validate", action="store_true"); ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--dev", default="cuda"); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    import torch
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(A.BASE)
    rows, cnt = build_rows(tok, a.k, a.limit)
    cls, fmt, but = vocab_classes(tok)
    for r in rows:
        r["fork"] = next((j for j in range(r["nval"]) if not fmt[r["cont"][j]]), -1)
    print(f"[a185] rows {len(rows)} (wrong {sum(r['group'] == 'wrong' for r in rows)}) | {cnt} | vocab classes "
          f"{ {CLS[c]: int((cls == c).sum()) for c in range(5)} } format {int(fmt.sum())} but {int(but.sum())}", flush=True)
    if a.dry:
        for r in rows[:3]:
            print(r["pid"], r["group"], repr(r["X"]), [tok.decode([i]) for i in r["rid"]], "| cont:", [tok.decode([i]) for i in r["cont"]])
        print("confirm:", [tok.decode([i]) for i in np.where(cls == 2)[0]][:40]); print("reopen:", [tok.decode([i]) for i in np.where(cls == 3)[0]][:40])
        sys.exit(0)
    vc = tuple(torch.tensor(x, device=a.dev) for x in (cls, fmt, but))
    os.makedirs(OUT, exist_ok=True)
    v = validate(rows, tok, vc, a.dev); json.dump(v, open(f"{OUT}/validate.json", "w"), indent=1, ensure_ascii=False)
    print("[a185] validate", {k: v[k] for k in ("pid", "max_abs_diff", "top1_same", "class_sum_maxdev", "pass")}, flush=True)
    if not v["pass"]:
        sys.exit(3)
    dists = [("base", A.BASE, "full"), ("teacher", A.BASE, "blind")] + [(n, A.model_path(r), "full") for n, r in RUNS.items()]
    M, model, cur = {}, None, None
    for name, path, ctx in dists:
        if path != cur:
            del model; torch.cuda.empty_cache(); model, cur = load(path, a.dev), path
        X = np.full((len(rows), a.k, 9), np.nan, np.float32)
        for i, r in enumerate(rows):
            X[i, :r["nval"]] = masses(model, r["full"] if ctx == "full" else r["head"], r["cont"], r["nval"], r["rid"], vc, a.dev)
            if i % 200 == 0:
                print(f"[a185] {name} {i}/{len(rows)} {r['pid']} ctx={len(r['full'])} end0={X[i, 0, 0]:.3f} reopen_mean={np.nanmean(X[i, :, 3]):.3f}", flush=True)
        M[name] = X
    res = dict(spec=__doc__, k=a.k, runs={n: dict(run=r, model=A.model_path(r)) for n, r in RUNS.items()}, base_model=A.BASE, selection=cnt, validate=v,
               classes=["end", "restate", "confirm", "reopen", "other", "other_format (part of other)", "reopen_but (part of reopen)", "top64_mass"],
               summary=summarize(rows, M, a.k))
    os.makedirs(os.path.dirname(FIG), exist_ok=True); json.dump(res, open(os.environ.get("RLBT_OUT", FIG), "w"), indent=1, ensure_ascii=False)
    np.savez_compressed(f"{OUT}/rows.npz", pid=np.array([r["pid"] for r in rows]), group=np.array([r["group"] for r in rows]), nval=np.array([r["nval"] for r in rows]),
                        fork=np.array([r["fork"] for r in rows]),
                        **{n.replace(" ", "_"): X for n, X in M.items()})
    s = res["summary"]
    for g in ("wrong", "right"):
        print(f"[a185] {g} n={s[g]['n_problems']} pos0..{a.k - 1} mean:", {d: {c: round(s[g][d]['mean_over_positions'][c]['mean'], 3) for c in ('end', 'restate', 'confirm', 'reopen')}
                                                                           for d in M}, flush=True)
    os._exit(0)
