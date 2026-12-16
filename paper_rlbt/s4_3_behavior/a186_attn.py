# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a186_attn.py (2026-11-09); only path lines differ (tests/check_copies.py).
r"""a186 (11-07, item 2): a178's attention measurement for several models through ONE code path (a178's select / capture / run_row are imported unchanged).
Same 60 rows as a178 (base-model test solutions, seed-0 sample: 30 wrong-first + 30 right-first problems, cap 16,384, >= 32 continuation tokens), same ids for
every model: full = prompt + first attempt up to the end of the first \boxed{..}; queries = the first <= 512 continuation tokens (each query = the position
that predicts that token). Per query, per layer: head-mean softmax mass on prompt / first attempt / continuation / key 0 (attention sink, inside the prompt).
Models: base, RLBT f_TdecayB0_s3_step20, RLRT f_pub_rlrt_s3_step60, GRPO first-attempt f_Ctrl0_s3_step100 (validation-chosen steps; a132.model_path).
Reported per group (wrong / right / all) and per model and model - base (paired by problem): layer-mean first-attempt mass, the same without key 0
(first / (1 - sink)), sink, prompt and continuation mass, per-layer first mass, and by token class of the PREDICTED token (a132 classes: boundary = first 3
tokens, copy, confirm, reopen, other) for both first-attempt mass and first-attempt mass without key 0. Statistic per problem = mean over its query tokens
(of that class); mean over problems, bootstrap 95% CI over problems (2,000, seed 0).
usage: a186_attn.py [--n 30] [--cap 16384] [--minc 32] [--limit-rows N] [--models base,RLBT,...]  -> paper/figures/data_1105/attn.json, eval/a178_attn/tokens_a186.npz"""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO))
import numpy as np  # noqa: E402
import a178_attn as T  # noqa: E402

A = T.A
FIG = (_REPO + "/paper/figures/data_1105/attn.json")
RUNS = {"RLBT": "f_TdecayB0_s3_step20", "RLRT": "f_pub_rlrt_s3_step60", "GRPO first-attempt": "f_Ctrl0_s3_step100"}
SPAN = dict(prompt=0, first=1, cont=2, sink=3)


def per_problem(rows, M, ix, f, cls=None):
    """f(X [L, 4, nq]) -> [L, nq] statistic; mean over layers and over the (class-k) query tokens of each row -> one value per row in ix."""
    out = []
    for i in ix:
        v = f(M[i]).mean(0)
        if cls is not None:
            m = np.array(rows[i]["cls"]) == cls
            if not m.any():
                continue
            v = v[m]
        out.append(float(v.mean()))
    return out


def summarize(rows, M):
    first = lambda x: x[:, 1]
    excl = lambda x: x[:, 1] / (1 - x[:, 3]).clip(1e-6)                     # first-attempt mass renormalised without key 0
    stats = dict(first=first, first_excl_sink=excl, sink=lambda x: x[:, 3], prompt=lambda x: x[:, 0], cont=lambda x: x[:, 2])
    out = {}
    for g in ("wrong", "right", "all"):
        ix = [i for i, r in enumerate(rows) if g == "all" or r["group"] == g]
        d = {}
        for name in M:
            for kind in ("abs", "minus_base"):
                if kind == "minus_base" and name == "base":
                    continue
                X = M[name] if kind == "abs" else [M[name][i] - M["base"][i] if i in ix else None for i in range(len(rows))]
                if kind == "minus_base":    # differences of ratios are taken per token before averaging (paired); sums are linear anyway
                    Xe = {i: excl(M[name][i]) - excl(M["base"][i]) for i in ix}
                key = name if kind == "abs" else f"{name} - base"; e = {}
                for s, f in stats.items():
                    if s == "first_excl_sink" and kind == "minus_base":
                        e[s] = T.boot([float(Xe[i].mean()) for i in ix])
                    else:
                        e[s] = T.boot(per_problem(rows, X, ix, f))
                e["first_per_layer"] = [float(np.mean([X[i][l, 1].mean() for i in ix])) for l in range(X[ix[0]].shape[0])]
                bc = {}
                for k, c in enumerate(T.CLS):
                    n_tok = int(sum((np.array(rows[i]["cls"]) == k).sum() for i in ix))
                    if kind == "abs":
                        xe = per_problem(rows, X, ix, excl, k)
                    else:
                        xe = [float(Xe[i].mean(0)[np.array(rows[i]["cls"]) == k].mean()) for i in ix if (np.array(rows[i]["cls"]) == k).any()]
                    bc[c] = dict(first=T.boot(per_problem(rows, X, ix, first, k)), first_excl_sink=T.boot(xe), n_tokens=n_tok)
                e["by_class"] = bc
                d[key] = e
        d["n_problems"], d["n_query_tokens"] = len(ix), int(sum(len(rows[i]["cont"]) for i in ix))
        out[g] = d
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cap", type=int, default=16384); ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--minc", type=int, default=32); ap.add_argument("--dev", default="cuda"); ap.add_argument("--limit-rows", type=int, default=0)
    ap.add_argument("--models", default="base,RLBT,RLRT,GRPO first-attempt"); ap.add_argument("--out", default=FIG)
    a = ap.parse_args()
    import torch
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(A.BASE)
    rows, cnt = T.select(tok, a.cap, a.n, a.minc)
    if a.limit_rows:
        rows = rows[:a.limit_rows // 2] + [r for r in rows if r["group"] == "right"][:a.limit_rows - a.limit_rows // 2]
    print(f"[a186] {len(rows)} rows (wrong {sum(r['group'] == 'wrong' for r in rows)}) | {cnt}", flush=True)
    if a.dev == "cpu":
        torch.set_num_threads(32)
    T.install_capture()
    paths = {"base": A.BASE, **{n: A.model_path(r) for n, r in RUNS.items()}}
    M = {}
    for name in a.models.split(","):
        model = T.load(paths[name], a.dev); M[name] = []
        for i, r in enumerate(rows):
            m, _ = T.run_row(model, r, a.dev)
            M[name].append(torch.stack([m[l] for l in sorted(m)]).numpy())                       # [L, 4 spans (prompt, first, cont, sink), nq]
            tot = M[name][-1][:, :3].sum(1)
            assert np.abs(tot - 1).max() < 1e-3, f"span masses do not sum to 1: {np.abs(tot - 1).max()}"
            if i % 10 == 0:
                print(f"[a186] {name} {i}/{len(rows)} {r['pid']} ctx={len(r['full']) + len(r['cont'])} first_mass={M[name][-1][:, 1].mean():.4f}", flush=True)
        del model; torch.cuda.empty_cache()
    res = dict(spec=__doc__, models=paths, runs=RUNS, cap=a.cap, n_per_group=a.n, min_cont_tokens=a.minc, query_tokens=T.NQ, selection=cnt,
               rows=[dict(pid=r["pid"], group=r["group"], first_answer=r["first_answer"], gold=r["gold"], n_prompt=r["nhead"], n_first=len(r["full"]) - r["nhead"],
                          n_query=len(r["cont"])) for r in rows], summary=summarize(rows, M))
    os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(res, open(a.out, "w"), indent=1)
    if a.out == FIG:
        np.savez_compressed(f"{T.OUT}/tokens_a186.npz", pid=np.array([r["pid"] for r in rows for _ in r["cont"]]), group=np.array([r["group"] for r in rows for _ in r["cont"]]),
                            cls=np.concatenate([np.array(r["cls"], np.int8) for r in rows]),
                            **{n.replace(" ", "_"): np.concatenate([m.transpose(2, 0, 1) for m in M[n]]).astype(np.float32) for n in M})   # [tokens, L, 4]
    s = res["summary"]
    for g in ("wrong", "right"):
        print(f"[a186] {g}:", {k: (round(v["first"]["mean"], 4), round(v["first_excl_sink"]["mean"], 4)) for k, v in s[g].items() if isinstance(v, dict)}, flush=True)
    os._exit(0)
