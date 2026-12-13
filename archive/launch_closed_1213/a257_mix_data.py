"""a257 (12-09): mc_pfx_mixed_1209.parquet = rows of the 5,757-row pool (mc_pfx_wide_route; contains all 1,190 rows of
mc_pfx_hedge_route) whose base-model continuation outcome is mixed at the training cap. CPU only, no generation.
Outcomes: the existing base screen eval/dapo_screen_{0..11} (Qwen3-4B-Instruct-2507, plain prompt, k 8, temperature 1, cap 8,192;
the pool p_succ equals its 8-sample mean on every row). Cap 7,168: a sample with n_tok >= 7,168 counts as truncated (reward 0,
PFX_TRUNC_R=0). Keep rows with 1 <= n_ok <= 7, n_ok = correct and not truncated. Uniform sample_weight = 1.0; schema unchanged.
Usage: python a257_mix_data.py [--check]"""
import glob, json, sys
import pandas as pd

D, CAP, MIN_ROWS = "/hdd_data/seungpil/scratch/", 7168, 250
POOL, BASE, OUT = D + "data/mc_pfx_wide_route.parquet", D + "data/mc_pfx_hedge_route.parquet", D + "data/mc_pfx_mixed_1209.parquet"


def screen():
    out = {}
    for d in sorted(glob.glob(D + "eval/dapo_screen_*")):
        sel = {int(r["pid"]): r for r in json.load(open(d + "/selection.json"))}
        for x in open(d + "/texts.jsonl"):
            t = json.loads(x); r = sel[int(t["pid"])]
            tr = bool(t["trunc"]) or int(t["n_tok"]) >= CAP
            out.setdefault((r["uid"], r["prefix"]), []).append((bool(t["final_correct"]) and not tr, tr))
    return out


def main(check):
    scr, W, H = screen(), pd.read_parquet(POOL), pd.read_parquet(BASE)
    key = lambda e: (e["problem_uid"], e["prefix"])
    assert all(len(scr[key(e)]) == 8 for e in W.extra_info), "pool row without 8 screened samples"
    ok = [sum(a for a, _ in scr[key(e)]) for e in W.extra_info]
    tr = [sum(b for _, b in scr[key(e)]) for e in W.extra_info]
    bad = [8 - o - t for o, t in zip(ok, tr)]
    m = [1 <= o <= 7 for o in ok]
    S = W[m].reset_index(drop=True)
    S["extra_info"] = [{**e, "sample_weight": 1.0} for e in S.extra_info]
    hk = {key(e) for e in H.extra_info}
    n_in = sum(key(e) in hk for e in S.extra_info)
    strict = sum(1 for o, b in zip(ok, bad) if o >= 1 and b >= 1)
    fw = sum(bool(e["first_wrong"]) for e in S.extra_info)
    print(f"[a257] pool {len(W)} rows; mixed (1<=n_ok<=7 at cap {CAP}) {len(S)} rows / {S.problem.nunique()} problems; "
          f"first-wrong {fw}; also in current file {n_in} ({n_in / max(1, len(S)):.1%}); "
          f"of which mixed only by truncation {len(S) - strict}; rows with any truncated sample {sum(t > 0 for t in tr)}")
    if len(S) < MIN_ROWS:
        print(f"[a257] STOP: {len(S)} < {MIN_ROWS} rows"); return 2
    if not check:
        S.to_parquet(OUT); print(f"[a257] wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main("--check" in sys.argv))
