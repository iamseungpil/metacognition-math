# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a150_clean_dapo.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""a150 step 1 (prereg 수정 100): clean DAPO-Math-17k -> /hdd_data/seungpil/scratch/data/std3200/clean_dapo.parquet.
Order: strip DAPO wrapper -> normalise whitespace -> exact dedupe on full text -> drop gold-disagreeing duplicates -> drop CJK
-> near-duplicate clusters (char 13-gram Jaccard >= .5, keep first) -> drop overlap with ALL eval sets
(J >= .5, or 13-gram containment of the eval problem >= .9, or exact). Counts after each step go to clean_dapo.counts.json.
usage: HF_HOME=... HF_DATASETS_OFFLINE=1 python a150_clean_dapo.py"""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import ast, hashlib, json, re, sys, zlib
import numpy as np
import pandas as pd
import scipy.sparse as sp

OUT = (_ROOT + "/scratch/data/std3200/")
D = (_ROOT + "/scratch/data/")
RAW = (_ROOT + "/scratch/hf_home/hub/datasets--BytedTsinghua-SIA--DAPO-Math-17k/snapshots/65877096c24ffa7abc4e4fa5edb95cf3413a5674/data/dapo-math-17k.parquet")
HEAD = re.compile(r"^Solve the following math problem step by step\..*?\n\n", re.S)
TAIL = re.compile(r"\s*Remember to put your answer on its own line after \"Answer:\"\.?\s*$")
CJK = re.compile(r"[　-〿㐀-䶿一-鿿＀-￯]")
EVALS = [("aime24", "hf:HuggingFaceH4/aime_2024:train"), ("aime25", "hf:math-ai/aime25:test"),
         ("hmmt25", "hf:MathArena/hmmt_feb_2025:train"), ("math500", "hf:HuggingFaceH4/MATH-500:test"),
         ("mathl5", "parquet:" + D + "eval_extra_mathl5.parquet"), ("hdev", "parquet:" + D + "hdev_all.parquet"),
         ("mmlupro", "parquet:" + D + "eval_extra_mmlupro.parquet"),
         ("aime26", "hf:MathArena/aime_2026:train"), ("hmmt26", "hf:MathArena/hmmt_feb_2026:train")]
counts: dict = {}


def log(k, v):
    counts[k] = v
    print(f"[a150-clean] {k}: {v}", flush=True)


def ws_norm(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    s = "\n".join(re.sub(r"[ \t]+", " ", ln).strip() for ln in s.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", s).strip()


def ovl_norm(s: str) -> str:   # overlap_1029.md rule
    s = s.lower().replace("\\dfrac", "\\frac")
    for t in ("\\displaystyle", "\\left", "\\right", "\\,", "\\;", "\\!", "\\ ", "$"):
        s = s.replace(t, "")
    return re.sub(r"\s+", "", s)


def shingles(s: str, n: int = 13) -> set:
    t = ovl_norm(s).encode("utf8")
    if len(t) <= n:
        return {zlib.crc32(t)}
    return {zlib.crc32(t[i:i + n]) for i in range(len(t) - n + 1)}


def to_csr(sets: list, vocab: dict) -> sp.csr_matrix:
    ind, ptr = [], [0]
    for s in sets:
        ind += [vocab[h] for h in s]
        ptr.append(len(ind))
    return sp.csr_matrix((np.ones(len(ind), dtype=np.float32), np.array(ind), np.array(ptr)), shape=(len(sets), len(vocab)))


def main():
    import os; sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO))
    from mc.rollout import load_problems
    raw = pd.read_parquet(RAW, columns=["prompt", "reward_model"])
    log("raw_rows", len(raw))
    raw["msg"] = [p[0]["content"] if not isinstance(p, str) else ast.literal_eval(p)[0]["content"] for p in raw["prompt"]]
    raw["gold"] = [str((r or {}).get("ground_truth", "")).strip() for r in raw["reward_model"]]
    pg = raw[["msg", "gold"]].drop_duplicates().reset_index(drop=True)
    log("distinct_prompt_gold_pairs", len(pg)); log("distinct_prompts", pg.msg.nunique())
    pg["problem"] = [ws_norm(TAIL.sub("", HEAD.sub("", m))) for m in pg.msg]
    log("wrapper_not_matched", int(sum(HEAD.search(m) is None or TAIL.search(m) is None for m in pg.msg)))
    pg["key"] = [" ".join(p.split()) for p in pg.problem]
    g = pg.groupby("key", sort=False)
    log("step2_unique_normalised_text(exact dedupe)", g.ngroups)
    ngold = g.gold.nunique()
    bad = set(ngold[ngold > 1].index)
    log("step3_groups_with_disagreeing_gold(dropped)", len(bad))
    d = pg[~pg.key.isin(bad)].drop_duplicates("key").reset_index(drop=True)
    log("after_step3", len(d))
    cjk = np.array([bool(CJK.search(p)) for p in d.problem])
    log("step4_cjk_dropped", int(cjk.sum()))
    d = d[~cjk].reset_index(drop=True)
    log("after_step4", len(d))
    ev = []   # (set name, problem, gold)
    for name, ds in EVALS:
        ps = load_problems(ds)
        ev += [(name, p["problem"], p["gold"]) for p in ps]
        log(f"eval_n_{name}", len(ps))
    tr_sh = [shingles(p) for p in d.problem]
    ev_sh = [shingles(p) for _, p, _ in ev]
    vocab = {h: i for i, h in enumerate(set().union(*tr_sh, *ev_sh))}
    A, B = to_csr(tr_sh, vocab), to_csr(ev_sh, vocab)
    na, nb = np.array([len(s) for s in tr_sh], dtype=np.float32), np.array([len(s) for s in ev_sh], dtype=np.float32)
    # step 5: near-duplicate clusters inside DAPO
    par = list(range(len(d)))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    npair, At = 0, A.T.tocsc()
    for i in range(0, len(d), 1000):
        M = (A[i:i + 1000] @ At).tocoo()
        r, c, v = M.row + i, M.col, M.data
        m = (c > r) & (v / (na[r] + na[c] - v) >= 0.5)
        for a_, b_ in zip(r[m], c[m]):
            npair += 1
            a, b = find(a_), find(b_)
            if a != b:
                par[max(a, b)] = min(a, b)     # keep the first in file order
    roots = np.array([find(i) for i in range(len(d))])
    drop5 = roots != np.arange(len(d))
    gold_dis = sum(1 for r in set(roots[drop5]) if d.gold[roots == r].nunique() > 1)
    log("step5_near_dup_pairs(J>=.5)", npair); log("step5_near_dup_dropped(keep one per cluster)", int(drop5.sum()))
    log("step5_clusters_with_different_golds(kept first anyway)", gold_dis)
    d = d[~drop5].reset_index(drop=True); A, na, tr_sh = A[~drop5], na[~drop5], [s for s, k in zip(tr_sh, drop5) if not k]
    log("after_step5", len(d))
    # step 6: overlap with all eval sets
    hit = np.zeros(len(d), bool); per = {}
    en = np.array([ovl_norm(e[1]) for e in ev]); tn = [ovl_norm(p) for p in d.problem]
    names = np.array([e[0] for e in ev])
    flag_j, flag_c, flag_x, detail = np.zeros((len(d), len(EVALS)), bool), np.zeros((len(d), len(EVALS)), bool), np.zeros((len(d), len(EVALS)), bool), []
    ei = {n: i for i, (n, _) in enumerate(EVALS)}
    Bt = B.T.tocsc()
    for i in range(0, len(d), 1000):
        M = (A[i:i + 1000] @ Bt).tocoo()
        r, c, v = M.row + i, M.col, M.data
        j, cont = v / (na[r] + nb[c] - v), v / nb[c]
        for r_, c_, j_, ct_ in zip(r[(j >= 0.5) | (cont >= 0.5)], c[(j >= 0.5) | (cont >= 0.5)], j[(j >= 0.5) | (cont >= 0.5)], cont[(j >= 0.5) | (cont >= 0.5)]):
            k = ei[names[c_]]
            if j_ >= 0.5:
                flag_j[r_, k] = True
            elif ct_ >= 0.9:        # eval problem (almost) verbatim inside a longer train problem; .5-.9 is generic phrase overlap (checked by hand)
                flag_c[r_, k] = True
            detail.append({"set": str(names[c_]), "J": round(float(j_), 3), "contain": round(float(ct_), 3), "train": d.problem[r_][:160],
                           "eval": ev[c_][1][:160], "same_gold": str(d.gold[r_]) == str(ev[c_][2])})
    exact = {n: set() for n, _ in EVALS}
    tset = {t: i for i, t in enumerate(tn)}
    for n, p, _ in ev:
        i = tset.get(ovl_norm(p))
        if i is not None:
            flag_x[i, ei[n]] = True
    for n, k in ei.items():
        per[n] = {"J>=.5": int(flag_j[:, k].sum()), "extra_by_containment>=.9": int(flag_c[:, k].sum()), "exact": int(flag_x[:, k].sum())}
    hit = (flag_j | flag_c | flag_x).any(1)
    log("step6_overlap_per_eval_set", per); log("step6_overlap_dropped_total", int(hit.sum()))
    d = d[~hit].reset_index(drop=True)
    log("after_step6(clean_pool)", len(d))
    d["uid"] = [hashlib.md5(p.encode()).hexdigest()[:12] for p in d.problem]
    assert d.uid.is_unique
    log("max_problem_chars", int(d.problem.str.len().max()))
    d[["uid", "problem", "gold"]].to_parquet(OUT + "clean_dapo.parquet", index=False)
    json.dump(counts, open(OUT + "clean_dapo.counts.json", "w"), indent=1)
    json.dump(detail, open(OUT + "clean_dapo.overlap_flagged.json", "w"), indent=1, ensure_ascii=False)
    print("[a150-clean] done", flush=True)


if __name__ == "__main__":
    main()
