# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a180_diversity.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""a180 (11-07, item 5a): answer diversity per problem over the 16 test solutions of each method at its chosen step.
Final answer = last \\boxed (mc.grade.boxed_answer, same as eval). Correctness = mc.grade.grade_math (same grader as summary.json acc; checked).
Distinct = greedy clustering with mc.grade.answers_equivalent_loose (same notion of 'same answer' as mc/eval.py revised).
Rows with no boxed answer are not an answer: counted as n_noans, excluded from distinct counts.
Out: paper/figures/data_1105/diversity.json"""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import json, sys, random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os; sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO))
from mc.grade import boxed_answer, grade_math, answers_equivalent_loose

E = Path((_ROOT + "/scratch/eval"))
OUT = Path((_REPO + "/paper/figures/data_1105/diversity.json"))
M = {"RLBT": "f_TdecayB0_s3_step20", "RLRT": "f_pub_rlrt_s3_step60", "GRPO full": "f_pub_grpo_s3_step100",
     "GRPO first-attempt": "f_Ctrl0_s3_step100", "RLSD": "f_pub_rlsd_paper_s3_step100", "SDPO": "f_pub_sdpo_ema_s3_step20",
     "Pair-SFT": "f_pairshr_s3_step92", "base": "rl_base"}
BM = ("aime24", "aime25", "hmmt25")


def prob(rows):
    ans = [boxed_answer(r["text"]) for r in rows]
    ok = [bool(grade_math(r["text"], str(r["gold"]))) for r in rows]
    def ncl(xs):
        reps = []
        for a in xs:
            if not any(answers_equivalent_loose(a, b) for b in reps):
                reps.append(a)
        return len(reps)
    have = [a for a in ans if a]
    wrong = [a for a, o in zip(ans, ok) if a and not o]
    return {"n": len(rows), "n_ok": sum(ok), "n_noans": len(rows) - len(have), "distinct": ncl(have),
            "distinct_wrong": ncl(wrong), "n_wrong_ans": len(wrong)}


def boot(vals, B=2000, seed=0):
    rng = random.Random(seed); n = len(vals)
    ms = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return [ms[int(.025 * B)], ms[int(.975 * B) - 1]]


def main():
    jobs = []
    for m, d in M.items():
        for b in BM:
            rows = [json.loads(l) for l in open(E / f"{d}_{b}" / "texts.jsonl")]
            g = {}
            for r in rows:
                g.setdefault(str(r.get("problem_id", r.get("group_id"))), []).append(r)
            for pid, rs in g.items():
                jobs.append((m, b, pid, rs))
    with ProcessPoolExecutor(48) as ex:
        res = list(ex.map(prob, [j[3] for j in jobs], chunksize=4))
    out = {"spec": __doc__, "methods": M, "by": {}}
    for m in M:
        out["by"][m] = {}
        for b in (*BM, "all"):
            sel = [r for j, r in zip(jobs, res) if j[0] == m and (b == "all" or j[1] == b)]
            dw = [r["distinct_wrong"] for r in sel if r["n_wrong_ans"] > 0]
            acc = sum(r["n_ok"] for r in sel) / sum(r["n"] for r in sel)
            out["by"][m][b] = {"n_problems": len(sel), "rows": sum(r["n"] for r in sel), "acc": acc,
                               "distinct_mean": sum(r["distinct"] for r in sel) / len(sel), "distinct_ci": boot([r["distinct"] for r in sel]),
                               "distinct_wrong_mean_all": sum(r["distinct_wrong"] for r in sel) / len(sel), "distinct_wrong_ci_all": boot([r["distinct_wrong"] for r in sel]),
                               "distinct_wrong_mean_given_wrong": sum(dw) / max(1, len(dw)), "n_problems_with_wrong": len(dw),
                               "wrong_answers_per_problem": sum(r["n_wrong_ans"] for r in sel) / len(sel),
                               "noans_rate": sum(r["n_noans"] for r in sel) / sum(r["n"] for r in sel)}
            if b != "all":
                s = json.load(open(E / f"{M[m]}_{b}" / "summary.json"))["acc"]
                out["by"][m][b]["summary_acc"] = s
                assert abs(s - acc) < 1e-9, (m, b, s, acc)
    out["per_problem"] = [{"method": j[0], "bench": j[1], "pid": j[2], **r} for j, r in zip(jobs, res)]
    Path(os.environ.get("RLBT_OUT", OUT)).write_text(json.dumps(out, indent=1))
    for m in M:
        a = out["by"][m]["all"]
        print(f"{m:20s} acc={a['acc']:.3f} distinct={a['distinct_mean']:.2f} {a['distinct_ci']} wrong_distinct(all)={a['distinct_wrong_mean_all']:.2f} wrong/prob={a['wrong_answers_per_problem']:.2f} noans={a['noans_rate']:.3f}")


if __name__ == "__main__":
    main()
