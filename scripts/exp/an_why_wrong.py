"""Why are answers wrong? Sorts every graded answer of stored evaluations (no generation) into one kind.
  python scripts/exp/an_why_wrong.py [--k 4] [--sets aime24,...] LABEL=NAME[@K] [...]   (NAME = eval folder f<K>bb_<NAME>_<set>, fbb_ for K=16;
                                                                                        looked up in RLBT_EVAL, then <keep>/reference_eval)
  python scripts/exp/an_why_wrong.py --list SUBSTRING                                            (eval names that contain it)
Kinds of a wrong answer (shares of all answers):
  cut          stopped at the token cap without a final answer
  no_answer    finished but no boxed answer
  kept_wrong   one final answer from the first box on, and it is wrong (the first answer was never changed)
  changed_ww   changed its answer, still wrong
  right_to_w   its first answer was right, it changed it to a wrong one
Problem side: a wrong answer on a problem the model never solves in K tries (out of reach) or sometimes solves (unsteady).
same_wrong_again: a finished wrong answer whose value another try of the same problem also gave.
Same rule as the 11-02 decline analysis (docs/RESULTS_cd9.md): cut share, accuracy of the finished answers, tokens."""
import argparse
import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mc.grade import grade_answer, grade_math, revision_zone  # noqa: E402
from scripts.exp.paths import P  # noqa: E402

SETS = "aime24,aime25,aime26,hmmt25,hmmt26"
KINDS = ("cut", "no_answer", "kept_wrong", "changed_ww", "right_to_w")


def kind(r: dict) -> str:
    text, gold = str(r.get("text") or ""), str(r.get("gold") or "")
    final = str(r.get("final_answer") or "")
    # grade the stored final answer as a box: same verdict as grading the text (the grader reads the last box),
    # without parsing 20k-token texts (slow, and runaway texts flood the log)
    if final and grade_math("\\boxed{" + final + "}", gold):
        return "right"
    if int(r.get("truncated") or 0):
        return "cut"
    z = revision_zone(text)
    if z is None:
        return "no_answer"
    if not z["revised"]:
        return "kept_wrong"
    return "right_to_w" if grade_answer(z["first_answer"], gold) else "changed_ww"


def one(roots: list[Path], name: str, k: int, sets: list[str]) -> dict | None:
    rows = []
    for s in sets:
        d = f"f{'' if k == 16 else k}bb_{name}_{s}"   # 16 samples: fbb_, others: f<K>bb_
        f = next((r / d / "texts.jsonl" for r in roots if (r / d / "texts.jsonl").is_file()), None)
        if f is None:
            print(f"[why] missing {d}", file=sys.stderr)
            return None
        rows += [dict(json.loads(line), set=s) for line in open(f)]
    for r in rows:
        r["kind"] = kind(r)
    solved: dict[tuple, int] = {}
    for r in rows:
        key = (r["set"], r.get("group_id") or r.get("problem_id"))
        solved[key] = solved.get(key, 0) + (r["kind"] == "right")
        r["key"] = key
    n = len(rows)
    wrong = [r for r in rows if r["kind"] != "right"]
    fin = [r for r in rows if r["kind"] != "cut"]
    out = {"n": n, "acc": 100 * (n - len(wrong)) / n}
    out.update({c: 100 * sum(r["kind"] == c for r in rows) / n for c in KINDS})
    out["acc_finished"] = 100 * sum(r["kind"] == "right" for r in fin) / max(1, len(fin))
    out["out_of_reach"] = 100 * sum(solved[r["key"]] == 0 for r in wrong) / n
    out["unsteady"] = 100 * sum(solved[r["key"]] > 0 for r in wrong) / n
    out["pass_at_k"] = 100 * sum(v > 0 for v in solved.values()) / len(solved)
    seen: dict[tuple, int] = {}
    for r in wrong:
        if r["kind"] != "cut":
            seen[(r["key"], str(r.get("final_answer")))] = seen.get((r["key"], str(r.get("final_answer"))), 0) + 1
    # a finished wrong answer whose value another try of the same problem also gave: stuck on one wrong result
    out["same_wrong_again"] = 100 * sum(seen.get((r["key"], str(r.get("final_answer"))), 0) >= 2
                                        for r in wrong if r["kind"] != "cut") / n
    tok = lambda rs: sum(float(r.get("n_tok") or 0) for r in rs) / max(1, len(rs)) / 1000  # noqa: E731
    out["tok_right_k"], out["tok_wrong_k"] = tok([r for r in rows if r["kind"] == "right"]), tok(wrong)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--sets", default=SETS)
    ap.add_argument("--list")
    a = ap.parse_args()
    logging.disable(logging.WARNING)   # math_verify warns with the whole text on odd answers
    roots = [Path(os.environ.get("RLBT_EVAL") or P["eval"])]
    ref = Path(os.environ.get("RLBT_KEEP") or P["keep"]) / "reference_eval"
    if ref.is_dir():
        roots.append(ref)   # evaluations brought from the first server (some hold summary.json only)
    if a.list:
        print("\n".join(sorted({p.name for r in roots for p in r.iterdir() if a.list in p.name})))
        return
    cols = ["acc", "pass_at_k", *KINDS, "acc_finished", "out_of_reach", "unsteady", "same_wrong_again", "tok_right_k", "tok_wrong_k"]
    print("| run | " + " | ".join(cols) + " |")
    print("|" + " --- |" * (len(cols) + 1))
    for spec in a.runs:
        label, name = spec.split("=", 1)
        name, _, k = name.partition("@")   # NAME@16 = that run's 16-sample evaluation
        o = one(roots, name, int(k or a.k), a.sets.split(","))
        if o:
            print(f"| {label} | " + " | ".join(f"{o[c]:.1f}" for c in cols) + " |")


if __name__ == "__main__":
    main()
