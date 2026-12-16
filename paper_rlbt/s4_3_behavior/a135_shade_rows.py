# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a135_shade_rows.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""a135 (10-29, HF forward, few rows): per-token data for the shading page - where does the blind teacher push, did training follow,
and does the trained model still lean on the first attempt?
Rows = rl_base test answers with >= 2 \\boxed: first wrong -> fixed ("fix"), first right -> kept ("keep", window >= MINW tokens).
Window = text after the first \\boxed, <= WIN tokens. Same token ids for both models (teacher forcing). Per window token:
  lp_base / lp_run = log p(y | problem + first attempt + window so far)        (before / after training; run = B s3 step 20)
  pmi_base / pmi_run = lp_* - log p_*(y | problem + window so far)              (teacher signal before / dependence after)
  cat = boundary (first 3 tokens) | copy (>= half of its chars inside a 12-char string of the first attempt) | confirm (regex) | other
Also own = B's own answer to the same problem (window after its first box, pmi_run only).
usage: a135_shade_rows.py [--n 20] [--win 360]   -> paper/figures/data_shade_rows.json"""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import argparse, json, re, sys

import os; sys.path.insert(0, os.environ.get("RLBT_S42", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../s4_2_analysis"))); sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO))
import a132_pmi_map as P  # noqa: E402
from mc.context import turn1_prompt  # noqa: E402
from mc.grade import boxed_spans, grade_answer, revision_zone  # noqa: E402

import os  # 11-03: run / output can be set by env (default = the earlier version, as before)
RUN = os.environ.get("A135_RUN", (_ROOT + "/scratch/models/merged_TdecayB_s3_step20_step20"))
RUN_EVAL = os.environ.get("A135_RUN_EVAL", "f_TdecayB_s3_step20")
OUT = os.environ.get("A135_OUT", (_REPO + "/paper/figures/data_shade_rows.json"))
MINW, NGRAM = 60, 12
CONFIRM = re.compile(r"(yes|consistent|correct|verified|verify|confirm|double[- ]check|indeed|✅|final answer|all steps)", re.I)


PIDS = [x for x in os.environ.get("A135_PIDS", "").split(",") if x]   # 11-06 fig:example: fixed problems (e.g. aime24:4, gold 110) instead of the fix/keep draw


def pick(tok, n, win):
    if PIDS:   # first base answer of each pid whose first box is wrong and that boxes again (the shown "before training" solution)
        out = []
        for pid in PIDS:
            for a in P.answers("rl_base"):
                z = revision_zone(a["text"]) if a["pid"] == pid else None
                if z and not grade_answer(z["first_answer"], a["gold"]):
                    out.append(dict(a, kind="example", X=z["first_answer"], Y=z["last_answer"])); break
        return out
    keep, seen = {"fix": [], "keep": []}, set()
    for a in P.answers("rl_base"):
        z = revision_zone(a["text"])
        if not z or a["pid"] in seen or len(a["text"]) > 12000:
            continue
        fc, lc = bool(grade_answer(z["first_answer"], a["gold"])), bool(grade_answer(z["last_answer"], a["gold"]))
        k = "fix" if (z["revised"] and not fc and lc) else "keep" if (fc and lc) else None
        if k is None or len(keep[k]) >= n // 2:
            continue
        sp = boxed_spans(a["text"])
        if k == "keep" and len(tok(a["text"][sp[0][2]:], add_special_tokens=False)["input_ids"]) < MINW:
            continue
        keep[k].append(dict(a, kind=k, X=z["first_answer"], Y=z["last_answer"])); seen.add(a["pid"])
    return keep["fix"] + keep["keep"]


def own_answer(pid):
    b, i = pid.split(":")
    for ln in open(f"{P.E}/{RUN_EVAL}_{b}/texts.jsonl"):
        r = json.loads(ln)
        t = str(r.get("text") or "")
        if str(r.get("problem_id")) == i and len(boxed_spans(t)) >= 1 and len(t) < 60000 and (not PIDS or grade_answer(boxed_spans(t)[-1][0], str(r.get("gold", r.get("answer", ""))))):
            return t   # 11-06: for fixed pids take RLBT's first solution that ends correct (the shown "after" solution)
    return None


def build(tok, problem, text, win):
    sp = boxed_spans(text); a0 = sp[0][2]
    head = turn1_prompt(tok, problem, "plain")
    enc = tok(text[a0:], add_special_tokens=False, return_offsets_mapping=True)
    return dict(full=tok(head + text[:a0], add_special_tokens=False)["input_ids"], blind=tok(head, add_special_tokens=False)["input_ids"],
                cont=enc["input_ids"][:win], offs=enc["offset_mapping"][:win], wtext=text[a0:], first=text[:sp[0][1]])


def cats(b, tokens):
    grams = {b["first"][i:i + NGRAM] for i in range(max(0, len(b["first"]) - NGRAM + 1))}
    w = b["wtext"]; cov = [False] * len(w)
    for c in range(max(0, len(w) - NGRAM + 1)):
        s = w[c:c + NGRAM]
        if s.strip() and s in grams:
            cov[c:c + NGRAM] = [True] * NGRAM
    out = []
    for i, ((s, e), t) in enumerate(zip(b["offs"], tokens)):
        if i < 3:
            out.append("boundary")
        elif e > s and sum(cov[s:e]) * 2 >= (e - s) and t.strip():
            out.append("copy")
        elif CONFIRM.search(w[max(0, s - 12):e + 12]) and t.strip():
            out.append("confirm")
        else:
            out.append("other")
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=20); ap.add_argument("--win", type=int, default=360)
    a = ap.parse_args()
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(P.BASE)
    picked = pick(tok, a.n, a.win)
    built = [build(tok, x["problem"], x["text"], a.win) for x in picked]
    owns = [own_answer(x["pid"]) for x in picked]
    obuilt = [build(tok, x["problem"], t, a.win) if t else None for x, t in zip(picked, owns)]
    obuilt = [b if b and len(b["cont"]) >= 5 else None for b in obuilt]
    lp = lambda m, ids, n: torch.cat([lf.gather(1, t[:, None])[:, 0] for lf, t in P.window_lp(m, ids, n)]).float().cpu().numpy()
    load = lambda p: AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16).to(P.DEV).eval()
    res = {}
    for name, path in (("base", P.BASE), ("run", RUN)):
        m = load(path)
        res[name] = [(lp(m, b["full"] + b["cont"], len(b["cont"])), lp(m, b["blind"] + b["cont"], len(b["cont"]))) for b in built]
        if name == "run":
            res["own"] = [(lp(m, b["full"] + b["cont"], len(b["cont"])), lp(m, b["blind"] + b["cont"], len(b["cont"]))) if b else None for b in obuilt]
        del m; torch.cuda.empty_cache()
    r3 = lambda v: [round(float(x), 3) for x in v]
    fix = lambda s: s.replace("�", "▯")
    out = []
    for i, (x, b) in enumerate(zip(picked, built)):
        (fb, bb), (fr, br) = res["base"][i], res["run"][i]
        toks = [fix(tok.decode([t])) for t in b["cont"]]
        row = dict(pid=x["pid"], kind=x["kind"], gold=x["gold"], X=x["X"], Y=x["Y"], problem=fix(x["problem"]),
                   first_attempt_tail=fix(x["text"][max(0, boxed_spans(x["text"])[0][2] - 600):boxed_spans(x["text"])[0][2]]),
                   tokens=toks, cat=cats(b, toks), lp_base=r3(fb), lp_run=r3(fr), pmi_base=r3(fb - bb), pmi_run=r3(fr - br))
        ob = obuilt[i]
        if ob is not None:
            (of, obl) = res["own"][i]; ot = owns[i]; s0 = boxed_spans(ot)[0][2]
            row["own"] = dict(first_attempt_tail=fix(ot[max(0, s0 - 600):s0]), tokens=[fix(tok.decode([t])) for t in ob["cont"]], pmi_run=r3(of - obl),
                              n_first_tokens=len(tok(ob["first"], add_special_tokens=False)["input_ids"]))
        out.append(row)
    summ = {}
    for c in ("boundary", "copy", "confirm", "other"):
        pb = [v for r in out for v, k in zip(r["pmi_base"], r["cat"]) if k == c]; pr = [v for r in out for v, k in zip(r["pmi_run"], r["cat"]) if k == c]
        d = [u - v for r in out for u, v, k in zip(r["lp_run"], r["lp_base"], r["cat"]) if k == c]
        summ[c] = dict(n=len(pb), pmi_base=round(float(np.mean(pb)), 3) if pb else None, pmi_run=round(float(np.mean(pr)), 3) if pr else None,
                       dlogp=round(float(np.mean(d)), 3) if d else None)
    json.dump(dict(_doc=__doc__.split("\n")[0], summary=summ, rows=out), open(OUT, "w"), ensure_ascii=False)
    print("[a135] summary", json.dumps(summ), flush=True)
    for o in out:
        print(f"[a135] {o['pid']} {o['kind']} n {len(o['tokens'])} corr(pmi_base,dlogp) {np.corrcoef(o['pmi_base'], np.array(o['lp_run']) - np.array(o['lp_base']))[0, 1]:.2f} "
              f"pmi mean {np.mean(o['pmi_base']):.2f} -> {np.mean(o['pmi_run']):.2f}", flush=True)


if __name__ == "__main__":
    main()
