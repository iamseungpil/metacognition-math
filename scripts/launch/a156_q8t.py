r"""a156 (11-01): Qwen3-8B data with the per-model commit threshold t (amendment 102; fallback rule: keep .5, lower t only when .5 cannot fill the row structure).
Same 893 problems, same rollouts, same box scores as data/pm893/q8/ (read only).  New folder data/pm893/q8_t0.22/ (symlink data/pm893/q8t22 -> q8_t0.22 so the
a153 scripts, which build paths from MN, work with MN=q8t22).  Names inside: tg pm893q8t22, prefix pm893_q8t22.  Nothing in data/pm893/q8/ is written.
Steps (all CPU except the screen jobs a153_screen.sh): prep -> cut -> assign -> plan R (+ screen jobs) -> final -> smokemix.  Old q8 screen results are reused for
identical pfx_id (same rollout, same box k = same prefix text, same 8 continuations); only prefixes that are new at t=.22 are screened.
usage: python a156_q8t.py prep | cut | assign | plan R | final | smokemix | all_cpu"""
import glob, json, os, shutil, subprocess, sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import a153_data as B  # noqa: E402
import a152_data as A  # noqa: E402
import pandas as pd  # noqa: E402

T = float(os.environ.get("CUT_T", "0.22")); MN = "q8t22"; OLD = "q8"; D = A.D
NEWDIR = B.PM + "q8_t0.22/"; OLDDIR = B.PM + "q8/"; TG, PF, OTG = "pm893q8t22", "pm893_q8t22", "pm893q8"
MODEL = D + "models/Qwen3-8B"; PY = "/hdd_data/seungpil/envs/verl09/bin/python"
B.CFG[MN] = ("Qwen3-8B", "gen_q8")


def prep():
    Path(NEWDIR).mkdir(parents=True, exist_ok=True)
    link = Path(B.PM + MN)
    if not link.exists():
        link.symlink_to("q8_t0.22")
    for f in ("select.json", "uids.parquet", "graded_cor.json"):
        shutil.copy(OLDDIR + f, NEWDIR + f)
    shutil.copy(OLDDIR + "pm893_q8_pub_train.parquet", NEWDIR + f"{PF}_pub_train.parquet")
    for g in range(4):
        for ext in (".parquet", ".texts.jsonl", ".summary.json"):
            shutil.copy(OLDDIR + f"{OTG}_pool_{g}{ext}", NEWDIR + f"{TG}_pool_{g}{ext}")
    A.P = NEWDIR
    for g in range(4):
        A.mid(TG, g)
        bs, ob = Path(D + f"eval/box_scores_{TG}_{g}"), D + f"eval/box_scores_{OTG}_{g}"
        if not bs.exists():
            bs.symlink_to(ob)                                   # box scores reused read-only (rollout texts identical)
    print(f"[a156] prep ok -> {NEWDIR}")


def cut():
    import mc.pool as mp
    orig = mp.pfx_commit_records
    mp.pfx_commit_records = lambda texts, rows, thr=0.5, **kw: orig(texts, rows, thr=T, **kw)   # only change: threshold .5 -> T
    for g in range(4):
        bs = D + f"eval/box_scores_{TG}_{g}/box_scores.jsonl"
        mp.main(["--pfx_from", NEWDIR + f"{TG}_mid_{g}.texts.jsonl", "--commit_scores", bs, "--probe_selection", D + "eval/probe_commit_selection.json",
                 "--val", D + "data/math_val_plain.parquet", "--model_path", MODEL, "--out", NEWDIR + f"{TG}_pfx_{g}.parquet"])
    print(f"[a156] cut ok t={T}")


def _old_results():
    A.P = OLDDIR
    try:
        return A.results(OTG, 99)
    finally:
        A.P = NEWDIR


def patch_results():
    orig = A.results
    df = pd.concat([pd.read_parquet(NEWDIR + f"{TG}_pfx_{g}.parquet") for g in range(4)], ignore_index=True)
    newrow = {dict(e)["pfx_id"]: i for i, e in enumerate(df["extra_info"])}
    old = _old_results()

    def res(tg, upto):
        out = orig(tg, upto)
        for pid, r in old.items():
            if pid in newrow and pid not in out:
                out[pid] = {**r, "row": df.iloc[newrow[pid]]}      # old screen numbers, NEW row (new sample weights are computed in final)
        return out
    A.results = res
    return len([p for p in old if p in newrow])


def main():
    a = sys.argv[1:]; A.P = NEWDIR
    if a[0] == "prep":
        prep()
    elif a[0] == "cut":
        cut()
    elif a[0] == "assign":
        B.assign(MN)
    elif a[0] == "plan":
        n = patch_results(); print(f"[a156] reused old screen results for {n} prefixes")
        sys.exit(0 if A.plan(TG, MODEL, int(a[1])) >= 0 else 1)
    elif a[0] == "final":
        n = patch_results(); print(f"[a156] reused old screen results for {n} prefixes")
        A.final(TG, MODEL, PF)
    elif a[0] == "smokemix":
        B.smokemix(MN)
    elif a[0] == "all_cpu":
        prep(); cut(); B.assign(MN)


if __name__ == "__main__":
    main()
