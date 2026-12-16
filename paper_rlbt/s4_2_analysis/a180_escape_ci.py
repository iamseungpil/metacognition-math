# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a180_escape_ci.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""a180 (11-07, item 5c): escape-test CIs from eval/a133_inject_m32768/<RUN>.jsonl (a133: base test prefixes cut after the first-answer line,
<=2 wrong-first + <=2 right-first rows per problem, k=4 continuations, max 32,768 new tokens). Same rows in the same order for every run
(checked: pid, X per row). fix = final correct on wrong-first rows; keep = final correct on right-first rows (= 1 - break).
Rate = mean over continuations. CI = problem-level bootstrap (resample problems with all their rows, 2000 draws, 95% percentile).
Paired diff vs RLBT (f_TdecayB0_s3_step20): same resampled problems for both runs. Out: paper/figures/data_1105/escape_ci.json"""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import json, random, sys
from collections import defaultdict
from pathlib import Path
D = Path(sys.argv[1] if len(sys.argv) > 1 else (_ROOT + "/scratch/eval/a133_inject_m32768"))
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else (_REPO + "/paper/figures/data_1105/escape_ci.json"))
REF = "f_TdecayB0_s3_step20"
CHOSEN = {"f_TdecayB0_s3_step20": "RLBT", "f_pub_rlrt_s3_step60": "RLRT", "f_pub_grpo_s3_step100": "GRPO full", "f_Ctrl0_s3_step100": "GRPO first-attempt",
          "f_pub_rlsd_paper_s3_step100": "RLSD", "f_pub_sdpo_ema_s3_step20": "SDPO", "f_pairshr_s3_step92": "Pair-SFT", "rl_base": "base"}
K = 4


def load(run):
    L = [json.loads(l) for l in open(D / f"{run}.jsonl")]
    assert len(L) % K == 0
    rows = []
    for i in range(0, len(L), K):
        g = L[i:i + K]; assert len({(x["pid"], x["X"], x["right"]) for x in g}) == 1
        rows.append(dict(pid=g[0]["pid"], X=g[0]["X"], right=g[0]["right"], ok=sum(x["fix"] for x in g) / K, trunc=sum(x["trunc"] for x in g) / K,
                         revise=sum(x["revise"] for x in g) / K))
    return rows


def stat(rows, pids, key="ok"):
    out = {}
    for cls, name in ((False, "fix_wrong_first"), (True, "keep_right_first")):
        v = [r[key] for p in pids for r in rows.get(p, []) if r["right"] == cls]
        out[name] = sum(v) / len(v) if v else float("nan")
    return out


def main():
    runs = sorted(p.stem for p in D.glob("*.jsonl"))
    data = {r: load(r) for r in runs}
    ref = data[REF]
    for r in runs:
        assert [(x["pid"], x["X"]) for x in data[r]] == [(x["pid"], x["X"]) for x in ref], r
    byp = {r: defaultdict(list) for r in runs}
    for r in runs:
        for x in data[r]:
            byp[r][x["pid"]].append(x)
    pids = sorted(byp[REF]); rng = random.Random(0); B = 2000
    draws = [[pids[rng.randrange(len(pids))] for _ in pids] for _ in range(B)]
    out = {"spec": __doc__, "dir": str(D), "n_problems": len(pids), "rows_wrong_first": sum(not x["right"] for x in ref),
           "rows_right_first": sum(x["right"] for x in ref), "k": K, "ref": REF, "runs": {}}
    q = lambda v: [sorted(v)[int(.025 * B)], sorted(v)[int(.975 * B) - 1]]
    for r in runs:
        pt, tr = stat(byp[r], pids), stat(byp[r], pids, "trunc")
        bs = [stat(byp[r], d) for d in draws]; bref = [stat(byp[REF], d) for d in draws]
        e = {"label": CHOSEN.get(r, ""), "chosen_step": r in CHOSEN}
        for k in pt:
            e[k] = pt[k]; e[k + "_ci"] = q([b[k] for b in bs]); e[k + "_trunc"] = tr[k]
            if r != REF:
                dv = [b[k] - c[k] for b, c in zip(bs, bref)]
                e[k + "_minus_RLBT"] = pt[k] - stat(byp[REF], pids)[k]; e[k + "_minus_RLBT_ci"] = q(dv)
                e[k + "_minus_RLBT_share_draws_ge0"] = sum(x >= 0 for x in dv) / B   # share of bootstrap draws where this run >= RLBT
        out["runs"][r] = e
        print(f"{r:30s} fix {e['fix_wrong_first']:.3f} {[round(x,3) for x in e['fix_wrong_first_ci']]} keep {e['keep_right_first']:.3f} {[round(x,3) for x in e['keep_right_first_ci']]}"
              + ("" if r == REF else f" | dfix {e['fix_wrong_first_minus_RLBT']:+.3f} {[round(x,3) for x in e['fix_wrong_first_minus_RLBT_ci']]} dkeep {e['keep_right_first_minus_RLBT']:+.3f} {[round(x,3) for x in e['keep_right_first_minus_RLBT_ci']]}"))
    out["missing_chosen"] = [k for k in CHOSEN if k not in runs]
    OUT.write_text(json.dumps(out, indent=1)); print("missing chosen:", out["missing_chosen"])


if __name__ == "__main__":
    main()
