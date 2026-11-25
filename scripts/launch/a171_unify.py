r"""a171 (11-05, amendment 111): RLBT-family data that covers ALL 893 problems of a model (same problems as its public-method runs).
Generalises a156_q8t.py (8B, t=.22) to any model: same 893 problems, same rollouts, same box scores, same cut rules; only
 (i) the commit threshold t = per-model value whose first-box pass rate matches 4B@.5 (.757 +- 1pp): 1.7B .44 (.756), 8B .22 (.749);
 (ii) `fill`: every problem still without a row gets ONE empty-first-attempt row (prefix "", trained as a plain GRPO row, no teacher loss:
     mc/train_hook.py cls "none"), sample_weight 1.0 (= the mean weight of the real rows, which keep the 4B weighting).
Old screen results of the source folder are reused for identical pfx_id; only new prefixes are screened (a153_screen.sh jobs, a171_chain.sh).
Writes only the new folder data/pm893/<NEW>/ (symlink data/pm893/<MN>).  Source folder is read only.
usage: MN=q17t44 python a171_unify.py prep|cut|assign|plan R|final|fill|smokemix      (MN = q17t44 | q8t22)"""
import json, os, shutil, sys
from collections import Counter
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import a153_data as B  # noqa: E402
import a152_data as A  # noqa: E402
import pandas as pd  # noqa: E402

CONF = {"q17t44": ("q17", 0.44, "q17_t0.44", "Qwen3-1.7B", "gen_q17"), "q8t22": ("q8", 0.22, "q8_t0.22", "Qwen3-8B", "gen_q8")}
MN = os.environ.get("MN", "q17t44"); OLD, T, NEW, MNAME, GEN = CONF[MN]; D = A.D
NEWDIR, OLDDIR = B.PM + NEW + "/", B.PM + OLD + "/"
TG, PF, OTG = f"pm893{MN}", f"pm893_{MN}", f"pm893{OLD}"
MODEL = D + "models/" + MNAME
B.CFG[MN] = (MNAME, GEN)


def prep():
    Path(NEWDIR).mkdir(parents=True, exist_ok=True)
    link = Path(B.PM + MN)
    if not link.exists():
        link.symlink_to(NEW)
    for f in ("select.json", "uids.parquet", "graded_cor.json"):
        shutil.copy(OLDDIR + f, NEWDIR + f)
    shutil.copy(OLDDIR + f"pm893_{OLD}_pub_train.parquet", NEWDIR + f"{PF}_pub_train.parquet")
    for g in range(4):
        for ext in (".parquet", ".texts.jsonl", ".summary.json"):
            shutil.copy(OLDDIR + f"{OTG}_pool_{g}{ext}", NEWDIR + f"{TG}_pool_{g}{ext}")
    A.P = NEWDIR
    for g in range(4):
        A.mid(TG, g)
        bs, ob = Path(D + f"eval/box_scores_{TG}_{g}"), D + f"eval/box_scores_{OTG}_{g}"
        if not bs.exists():
            bs.symlink_to(ob)                                   # box scores reused read-only (rollout texts identical)
    print(f"[a171] prep ok -> {NEWDIR}")


def cut():
    import mc.pool as mp
    orig = mp.pfx_commit_records
    mp.pfx_commit_records = lambda texts, rows, thr=0.5, **kw: orig(texts, rows, thr=T, **kw)   # only change: threshold .5 -> T
    for g in range(4):
        bs = D + f"eval/box_scores_{TG}_{g}/box_scores.jsonl"
        mp.main(["--pfx_from", NEWDIR + f"{TG}_mid_{g}.texts.jsonl", "--commit_scores", bs, "--probe_selection", D + "eval/probe_commit_selection.json",
                 "--val", D + "data/math_val_plain.parquet", "--model_path", MODEL, "--out", NEWDIR + f"{TG}_pfx_{g}.parquet"])
    print(f"[a171] cut ok t={T}")


def patch_results():
    orig = A.results
    df = pd.concat([pd.read_parquet(NEWDIR + f"{TG}_pfx_{g}.parquet") for g in range(4)], ignore_index=True)
    newrow = {dict(e)["pfx_id"]: i for i, e in enumerate(df["extra_info"])}
    A.P = OLDDIR
    try:
        old = A.results(OTG, 99)
    finally:
        A.P = NEWDIR

    def res(tg, upto):
        out = orig(tg, upto)
        for pid, r in old.items():
            if pid in newrow and pid not in out:
                out[pid] = {**r, "row": df.iloc[newrow[pid]]}      # old screen numbers, NEW row (weights are recomputed in final)
        return out
    A.results = res
    return len([p for p in old if p in newrow])


def fill():
    """Add one empty-first-attempt row for every problem of the 893 that has no row after final (amendment 111 (ii))."""
    import hashlib, numpy as np
    out = pd.read_parquet(NEWDIR + f"{PF}_B_train.parquet"); pub = pd.read_parquet(NEWDIR + f"{PF}_pub_train.parquet")
    have = {str(dict(e)["problem_uid"]) for e in out["extra_info"]}
    if any(str(dict(e).get("prefix", "x")) == "" for e in out["extra_info"]):
        print("[a171] fill already done"); return
    g = json.load(open(NEWDIR + "graded_cor.json")); cor = dict(zip(g["uids"], np.array(g["cor"], dtype=float).mean(1)))
    tmpl = dict(out["extra_info"].iloc[0]); r0 = out.iloc[0]; add = []
    for _, p in pub.iterrows():
        q = str(dict(p["extra_info"])["problem"]); u = hashlib.md5(q.encode()).hexdigest()[:12]
        if u in have:
            continue
        gold = str(dict(p["reward_model"])["ground_truth"])
        e = {k: tmpl[k] for k in tmpl}
        e.update(problem=q, gold=gold, label=gold, pfx_id=f"{u}:empty", problem_uid=u, problem_idx=int(dict(p["extra_info"]).get("index", -1)),
                 prefix="", first_answer="", first_wrong=True, weight=1.0, box_k=-1, commit_weight=float("nan"), sample_weight=1.0,
                 p_succ=float(cor[u]), src=TG + "_empty", route_blind=True, succ_bank=np.array([], dtype=object), fail_bank=np.array([], dtype=object))
        row = r0.copy(); row["problem"] = q; row["gold"] = gold; row["reward_model"] = {"style": "rule", "ground_truth": gold}
        row["prompt"] = p["prompt"]; row["extra_info"] = e; add.append(row)
    full = pd.concat([out, pd.DataFrame(add)], ignore_index=True)
    assert full["problem"].nunique() == len(pub) == 893, (full["problem"].nunique(), len(pub))
    full.to_parquet(NEWDIR + f"{PF}_B_train.parquet", index=False)
    rep = json.load(open(NEWDIR + f"{PF}_report.json"))
    rep.update(empty_rows=len(add), rows_with_empty=len(full), problems_with_rows_incl_empty=int(full["problem"].nunique()), threshold=T,
               rows_per_problem_incl_empty=dict(Counter(Counter(str(dict(e)["problem_uid"]) for e in full["extra_info"]).values())))
    Path(NEWDIR + f"{PF}_report.json").write_text(json.dumps(rep, indent=1))
    print(f"[a171] FILL t={T}: real rows {len(out)} on {len(have)} problems + {len(add)} empty rows -> {len(full)} rows, {full['problem'].nunique()} problems")


def main():
    a = sys.argv[1:]; A.P = NEWDIR
    if a[0] == "prep":
        prep()
    elif a[0] == "cut":
        cut()
    elif a[0] == "assign":
        B.assign(MN)
    elif a[0] == "plan":
        n = patch_results(); print(f"[a171] reused old screen results for {n} prefixes")
        sys.exit(0 if A.plan(TG, MODEL, int(a[1])) >= 0 else 1)
    elif a[0] == "final":
        n = patch_results(); print(f"[a171] reused old screen results for {n} prefixes")
        A.final(TG, MODEL, PF)
    elif a[0] == "fill":
        fill()
    elif a[0] == "smokemix":
        B.smokemix(MN)


if __name__ == "__main__":
    main()
