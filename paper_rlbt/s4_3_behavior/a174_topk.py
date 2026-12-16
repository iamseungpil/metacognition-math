# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a174_topk.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""a174 (11-06): the next-token distribution in context, for fig:pmi. On the base model's solution of A174_PID (default aime24:4,
the fig:example problem), after its first \\boxed: pick the A174_K window tokens with the largest PMI with the first attempt (base model)
plus the first confirming word, and at each give the top-8 next-token probabilities of
  student before training = base(problem + first attempt + window so far),  teacher = base(problem + window so far),
  student after training  = RUN(problem + first attempt + window so far),   with each distribution's entropy.
usage: A174_RUN=<merged RLBT> python a174_topk.py [--win 600]  -> A174_OUT (json)"""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import argparse, json, os, re, sys
os.environ.setdefault("A135_PIDS", os.environ.get("A174_PID", "aime24:4"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO))
import a135_shade_rows as S  # noqa: E402
P = S.P
RUN = os.environ.get("A174_RUN", (_ROOT + "/scratch/models/merged_TdecayB0_s3_step20_step20"))
OUT = os.environ.get("A174_OUT", (_ROOT + "/scratch/analysis/u_checks_0925/data_topk_aime24_4.json"))
K = int(os.environ.get("A174_K", "3"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--win", type=int, default=600); a = ap.parse_args()
    import numpy as np, torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(P.BASE)
    x = S.pick(tok, 2, a.win)[0]; b = S.build(tok, x["problem"], x["text"], a.win); n = len(b["cont"])
    load = lambda p: AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16).to(P.DEV).eval()
    dist = lambda m, ids: torch.cat([lf for lf, _ in P.window_lp(m, ids, n)]).float().cpu()       # [n, V] log-probs
    base = load(P.BASE); Lf = dist(base, b["full"] + b["cont"]); Lb = dist(base, b["blind"] + b["cont"]); del base; torch.cuda.empty_cache()
    run = load(RUN); Lr = dist(run, b["full"] + b["cont"]); del run
    tgt = torch.tensor(b["cont"]); pmi = (Lf.gather(1, tgt[:, None]) - Lb.gather(1, tgt[:, None]))[:, 0].numpy()
    toks = [tok.decode([t]) for t in b["cont"]]
    ok = [i for i in range(3, n) if toks[i].strip()]
    pos = sorted(sorted(ok, key=lambda i: -pmi[i])[:K])
    conf = next((i for i in ok if re.search(r"\b(yes|correct|consistent|confirm|matches|verified|indeed)\b", toks[i], re.I)), None)
    if conf is not None and conf not in pos: pos.append(conf)
    H = lambda L: float(-(L.exp() * L).sum())
    rows = []
    for i in pos:
        top = sorted(set(torch.topk(Lf[i], 6).indices.tolist()) | set(torch.topk(Lb[i], 6).indices.tolist()) | set(torch.topk(Lr[i], 6).indices.tolist()),
                     key=lambda t: -float(Lf[i, t].exp()))[:10]
        rows.append(dict(pos=i, context="".join(toks[max(0, i - 30):i]), token=toks[i], pmi=round(float(pmi[i]), 3),
                         H=dict(student_before=H(Lf[i]), teacher=H(Lb[i]), student_after=H(Lr[i])),
                         top=[dict(tok=tok.decode([t]), student_before=float(Lf[i, t].exp()), teacher=float(Lb[i, t].exp()), student_after=float(Lr[i, t].exp())) for t in top]))
    json.dump(dict(pid=x["pid"], gold=x["gold"], first_answer=x["X"], rows=rows), open(OUT, "w"), indent=1, ensure_ascii=False)
    for r in rows: print(r["pos"], repr(r["context"][-40:]), repr(r["token"]), r["pmi"], {k: round(v, 2) for k, v in r["H"].items()})


if __name__ == "__main__":
    main()
