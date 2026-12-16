# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a193_semdiv.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""a193 (11-07): semantic diversity of the 16 test solutions per problem, per method.
Run: a193_semdiv.py [--limit N] [--window 4096] [--device cuda|cpu]
"""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import argparse, json, os, sys, hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

REPO = os.environ.get("RLBT_REPO", _REPO)
sys.path.insert(0, REPO)
from mc.grade import grade_math  # same grader as a180_diversity.py / summary.json acc

E = Path((_ROOT + "/scratch/eval"))
CACHE = Path(os.environ.get("RLBT_CACHE", (_ROOT + "/scratch/analysis/u_checks_0925/semdiv_1107")))
DIV = Path(REPO) / "paper/figures/data_1105/diversity.json"
OUT = Path(REPO) / "paper/figures/data_1105/semantic_diversity.json"
BENCH = ("aime24", "aime25", "hmmt25")
MODEL = "Qwen/Qwen3-Embedding-0.6B"
NBOOT, SEED = 2000, 0

DOC = ("MAIN window = 'whole': every solution split into consecutive W-token chunks, chunk vectors averaged with token-count weights, L2-normalised (covers the full text). "
       "Semantic diversity of the 16 test solutions per problem (item a193, 11-07). Texts: scratch/eval/<dir>_{aime24,aime25,hmmt25}/texts.jsonl, "
       "methods and dirs = diversity.json 'methods' (+ base=rl_base). Embedding: Qwen/Qwen3-Embedding-0.6B via plain transformers (bf16 on GPU, fp32 on CPU), "
       "no instruction prefix, last-token pooling on the final <|endoftext|> token (appended by us), L2-normalised; right padding + gather of the last real token "
       "(identical to left padding for a causal model). Windows (W tokens of the embedding tokenizer, default 4096): "
       "'first' = first W tokens of the solution; 'approach' = text before the first '\\boxed{' (whole text if no box; if the prefix is empty, whole text), truncated to W tokens. "
       "Per problem: mean pairwise cosine distance (1-cos) over all 16 solutions ('all'), and over the correct solutions only ('correct', problems with >=2 correct; "
       "correctness = mc.grade.grade_math(text, gold), same as summary acc). Per method: mean over problems; 95% CI = percentile bootstrap over problems "
       "(2000 resamples, seed 0). Paired differences (method - base, method - RLBT): same problems, same bootstrap indices; for 'correct', only problems valid for both "
       "(>=2 correct in each), mean and CI over those. 'ci_*' keys are [lo, hi]. trunc_frac = share of rows longer than W tokens in that window.")


def _alarm(*_):
    raise TimeoutError


def _grade(a):
    # 11-08: one RLRT text hung grade_math for 7 h; a 20 s alarm per answer counts it wrong (rare; logged by count)
    import signal
    t, g = a
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(20)
    try:
        return bool(grade_math(t, str(g)))
    except BaseException:
        return False
    finally:
        signal.alarm(0)


def load_rows(d, limit):
    out = {}
    for b in BENCH:
        rows = [json.loads(l) for l in open(E / f"{d}_{b}" / "texts.jsonl")]
        g = {}
        for r in rows:
            g.setdefault(int(r["problem_id"]), []).append(r)
        pids = sorted(g)[: limit or None]
        out[b] = {p: g[p] for p in pids}
    return out


def grades(method, d, data, pool, limit):
    f = CACHE / f"grades_{d}_L{limit}.json"
    if f.exists():
        return json.load(open(f))
    res = {}
    for b in BENCH:
        for p, rs in data[b].items():
            res[f"{b}|{p}"] = list(pool.map(_grade, [(r["text"], r["gold"]) for r in rs], chunksize=1))
    json.dump(res, open(f, "w"))
    return res


@__import__("torch").no_grad()
def embed(ids_list, model, dev, max_tokens=49152, max_bs=32):
    import torch
    order = sorted(range(len(ids_list)), key=lambda i: len(ids_list[i]))
    out = np.zeros((len(ids_list), model.config.hidden_size), np.float32)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and j - i < max_bs and (j - i + 1) * len(ids_list[order[j]]) <= max_tokens:
            j += 1
        idx = order[i:j]
        L = max(len(ids_list[k]) for k in idx)
        x = torch.zeros(len(idx), L, dtype=torch.long)
        m = torch.zeros(len(idx), L, dtype=torch.long)
        for r, k in enumerate(idx):
            n = len(ids_list[k]); x[r, :n] = torch.tensor(ids_list[k]); m[r, :n] = 1
        h = model(input_ids=x.to(dev), attention_mask=m.to(dev)).last_hidden_state
        last = h[torch.arange(len(idx)), (m.sum(1) - 1).to(dev)].float()
        last = torch.nn.functional.normalize(last, p=2, dim=1)
        out[idx] = last.cpu().numpy()
        i = j
    return out


def mean_dist(E_):
    n = len(E_)
    S = E_ @ E_.T
    return float(1.0 - (S.sum() - np.trace(S)) / (n * (n - 1)))


def boot(x, y=None, rng_idx=None):
    """x (and y) per-problem arrays with NaN = invalid. Returns mean and [lo, hi] of x (or x-y over problems valid in both)."""
    v = x if y is None else x - y
    ok = ~np.isnan(v)
    n = len(v)
    vv = np.where(ok, v, 0.0)
    num = vv[rng_idx].sum(1)
    den = ok[rng_idx].sum(1)
    b = num[den > 0] / den[den > 0]
    lo, hi = np.percentile(b, [2.5, 97.5])
    return {"mean": float(vv.sum() / ok.sum()) if ok.any() else None, "ci": [float(lo), float(hi)], "n_problems": int(ok.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--window", type=int, default=4096)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    import torch
    from transformers import AutoTokenizer, AutoModel
    CACHE.mkdir(parents=True, exist_ok=True)
    methods = json.load(open(DIV))["methods"]
    methods.setdefault("base", "rl_base")
    dev = a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    model = AutoModel.from_pretrained(MODEL, local_files_only=True, torch_dtype=torch.bfloat16 if dev != "cpu" else torch.float32).to(dev).eval()
    W = a.window
    pool = ProcessPoolExecutor(min(16, os.cpu_count() or 4))
    res, per = {}, {}
    for name, d in methods.items():
        data = load_rows(d, a.limit)
        gr = grades(name, d, data, pool, a.limit)
        keys, rows = [], []
        for b in BENCH:
            for p, rs in data[b].items():
                assert len(rs) == 16, (d, b, p, len(rs))
                keys.append((b, p)); rows += rs
        texts = [r["text"] for r in rows]
        full = tok(texts, add_special_tokens=False)["input_ids"]
        cut = [t.split("\\boxed{", 1)[0] if "\\boxed{" in t else t for t in texts]
        nfb = sum(1 for t, c in zip(texts, cut) if not c.strip())
        cut = [c if c.strip() else t for t, c in zip(texts, cut)]
        appr = tok(cut, add_special_tokens=False)["input_ids"]
        info = {"mean_full_tokens": float(np.mean([len(x) for x in full])), "approach_fallback_rows": nfb}
        embs = {}
        for wn, ids in (("first", full), ("approach", appr)):
            w_ids = [x[:W] + [eos] for x in ids]
            info[f"trunc_frac_{wn}"] = float(np.mean([len(x) > W for x in ids]))
            info[f"mean_tokens_{wn}"] = float(np.mean([len(x) for x in w_ids]))
            key = hashlib.md5(json.dumps([d, wn, W, a.limit]).encode()).hexdigest()[:10]
            f = CACHE / f"emb_{d}_{wn}_W{W}_L{a.limit}_{key}.npy"
            if f.exists():
                embs[wn] = np.load(f)
            else:
                embs[wn] = embed(w_ids, model, dev); np.save(f, embs[wn])
        # 'whole' (main, 11-07): the WHOLE solution, split into consecutive W-token chunks; each chunk embedded like a window,
        # then the token-count-weighted mean of the chunk vectors, L2-normalised -> every token of every solution counts once.
        chunks, own, wts = [], [], []
        for r_i, x in enumerate(full):
            for s0 in range(0, max(len(x), 1), W):
                c = x[s0:s0 + W]
                if c: chunks.append(c + [eos]); own.append(r_i); wts.append(len(c))
        info["mean_chunks_whole"] = float(len(chunks) / max(len(full), 1))
        key = hashlib.md5(json.dumps([d, "whole", W, a.limit]).encode()).hexdigest()[:10]
        f = CACHE / f"emb_{d}_whole_W{W}_L{a.limit}_{key}.npy"
        if f.exists():
            embs["whole"] = np.load(f)
        else:
            Ec = embed(chunks, model, dev)
            Ew = np.zeros((len(full), Ec.shape[1]), np.float32)
            np.add.at(Ew, np.array(own), Ec * np.array(wts, np.float32)[:, None])
            Ew /= np.linalg.norm(Ew, axis=1, keepdims=True) + 1e-12
            embs["whole"] = Ew; np.save(f, Ew)
        P = len(keys)
        dist = {(wn, sub): np.full(P, np.nan) for wn in embs for sub in ("all", "correct")}
        accs = []
        for i, (b, p) in enumerate(keys):
            ok = np.array(gr[f"{b}|{p}"], bool); accs.append(ok.mean())
            for wn, Em in embs.items():
                blk = Em[i * 16:(i + 1) * 16]
                dist[(wn, "all")][i] = mean_dist(blk)
                if ok.sum() >= 2:
                    dist[(wn, "correct")][i] = mean_dist(blk[ok])
        res[name] = {"dir": d, "keys": keys, "acc": float(np.mean(accs)), "info": info, "dist": dist}
        print(name, d, "acc %.3f" % np.mean(accs), {k: round(float(np.nanmean(v)), 4) for k, v in dist.items()}, flush=True)

    P = len(res["base"]["keys"])
    for r in res.values():
        assert r["keys"] == res["base"]["keys"]
    rng = np.random.default_rng(SEED)
    ridx = rng.integers(0, P, (NBOOT, P))
    benches = np.array([k[0] for k in res["base"]["keys"]])
    out = {"_doc": DOC, "window_tokens": W, "limit": a.limit, "n_problems": P, "methods": methods, "device": dev, "results": {}, "per_problem": {}}
    for name, r in res.items():
        o = {"dir": r["dir"], "acc": r["acc"], **r["info"]}
        for (wn, sub), x in r["dist"].items():
            o[f"{wn}_{sub}"] = boot(x, None, ridx)
            o[f"{wn}_{sub}_by_bench"] = {b: (float(np.nanmean(x[benches == b])) if (~np.isnan(x[benches == b])).any() else None) for b in BENCH}
            for ref in ("base", "RLBT"):
                if ref in res and name != ref:
                    o[f"{wn}_{sub}_diff_vs_{ref}"] = boot(x, res[ref]["dist"][(wn, sub)], ridx)
        out["results"][name] = o
        out["per_problem"][name] = {"keys": [f"{b}|{p}" for b, p in r["keys"]],
                                    **{f"{wn}_{sub}": [None if np.isnan(v) else float(v) for v in x] for (wn, sub), x in r["dist"].items()}}
    f = Path(a.out) if a.out else (OUT if not a.limit else CACHE / f"smoke_L{a.limit}_W{W}.json")
    json.dump(out, open(f, "w"), indent=1)
    print("wrote", f)


if __name__ == "__main__":
    main()
