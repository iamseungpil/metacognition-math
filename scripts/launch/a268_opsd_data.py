"""a268 (12-13) = a218_opsd_data.py (archive/old_1121) for the NEW common setting: all DAPO problems (std3200/dapo_asis), public prompt
(pub_train_dapoasis_base_boxed_all.parquet). Same rules as a218, only the source of solutions and the paths change:
  key       = exact raw_prompt[-1].content of every training row (rows with the same text share one key);
  source    = std3200/gen_asis_base_boxed/shard*of16.jsonl (Qwen3-4B-Instruct-2507, same public prompt; per uid: texts, n_tok, finish), joined to
              the training rows by uid (training row i = dapo_asis row i, checked); a duplicated text pools the solutions of all its rows;
  candidate = graded correct by OUR grader (a130_reward.compute_score = mc.grade.grade_math on the full text, against that row's gold), has \\boxed,
              finish == "stop" (a text cut at the length limit is never taken), sorted not-revised first (revised = mc.grade.revision_zone: first boxed
              answer not loosely equal to the final one, the rule of mc/pool.py that made a218's "revised" field), then shortest n_tok, then source order;
  no candidate -> "The correct answer is: \\boxed{gold}." (a218's answer-only text). Length cap = --cap (0 = none); the main run uses --cap 8192 (a218's value) since the worst-case memory test of 12-13.
Out: --out {key: reference text} + <out>.summary.json.
usage: CUDA_VISIBLE_DEVICES="" sdanalysis-python a268_opsd_data.py --train T.parquet --plist dapo_asis.parquet --gen DIR [--out refs.json]"""
import argparse, glob, json, sys
from collections import Counter, defaultdict

import pandas as pd

sys.path.insert(0, "/hdd_data/seungpil/scratch/analysis/u_checks_0925")
sys.path.insert(0, "/home/ubuntu/seungpil/metacognition-math")
from a130_reward import compute_score  # noqa: E402
from mc.grade import revision_zone  # noqa: E402

D = "/hdd_data/seungpil/scratch/data/"
ANS = "The correct answer is: \\boxed{{{}}}."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=D + "pub_train_dapoasis_base_boxed_all.parquet")
    ap.add_argument("--plist", default=D + "std3200/dapo_asis.parquet")
    ap.add_argument("--gen", default=D + "std3200/gen_asis_base_boxed")
    ap.add_argument("--out", default=D + "opsd_refs_dapoasis_base_boxed.json")
    ap.add_argument("--cap", type=int, default=0)   # [12-13] 0 = no cap; N = a text longer than N tokens is never taken (worst-case memory test, ledger 12-13)
    a = ap.parse_args()
    pub, pl = pd.read_parquet(a.train), pd.read_parquet(a.plist)
    assert len(pub) == len(pl), (len(pub), len(pl))
    gen = {}
    for f in sorted(glob.glob(a.gen.rstrip("/") + "/shard*of16.jsonl")):
        for x in open(f):
            if x.strip():
                r = json.loads(x); gen[r["uid"]] = r
    rows = defaultdict(list)   # key -> [(uid, gold)]
    for i, (p, e, rm) in enumerate(zip(pub["prompt"], pub["extra_info"], pub["reward_model"])):
        assert dict(e)["problem"] == pl.problem[i] and str(rm["ground_truth"]) == str(pl.gold[i]), f"row {i}: train/plist mismatch"
        rows[p[-1]["content"]].append((pl.uid[i], str(rm["ground_truth"])))
    gold_conflict = sum(len({g for _, g in v}) > 1 for v in rows.values())
    refs, kind, lens, n_seen, n_cut, n_nogen, n_over = {}, Counter(), [], Counter(), 0, 0, 0
    for k, v in rows.items():
        cand, seen = [], 0
        for uid, gold in v:
            r = gen.get(uid)
            if r is None:
                n_nogen += 1; continue
            for t, nt, fin in zip(r["texts"], r["n_tok"], r["finish"]):
                seen += 1
                if fin != "stop":
                    n_cut += 1; continue
                if a.cap and int(nt) > a.cap:
                    n_over += 1; continue
                if "\\boxed" not in t or not compute_score("", t, gold)["score"]:
                    continue
                z = revision_zone(t)
                cand.append((bool(z and z["revised"]), int(nt), len(cand), t))
        n_seen[seen] += 1
        if cand:
            c = min(cand)
            refs[k] = c[3]; kind["solution_revised" if c[0] else "solution"] += 1; lens.append(c[1])
        else:
            refs[k] = ANS.format(v[0][1]); kind["answer_only"] += 1
    assert len(refs) == len(rows)
    json.dump(refs, open(a.out, "w"), ensure_ascii=False)
    lens.sort()
    w = Counter(p[-1]["content"] for p in pub["prompt"])
    row_sol = sum(n for u, n in w.items() if not refs[u].startswith("The correct answer is: \\boxed"))
    summ = dict(problems=len(rows), kinds=dict(kind), solutions_seen_per_problem=dict(sorted(Counter(n_seen).items())),
                ref_tokens=dict(min=lens[0], median=lens[len(lens) // 2], p95=lens[int(.95 * len(lens))], max=lens[-1]) if lens else None,
                cap_tokens=a.cap or None, texts_skipped_over_cap=n_over, texts_skipped_length_finish=n_cut, rows_without_solutions=n_nogen, keys_with_gold_conflict=gold_conflict,
                train_rows_with_solution=row_sol, train_rows=len(pub), share_rows_with_solution=round(row_sol / len(pub), 4),
                out=a.out, sources=dict(train=a.train, plist=a.plist, gen=a.gen + "/shard*of16.jsonl (Qwen3-4B-Instruct-2507, base_boxed prompt)",
                                        grader="a130_reward.compute_score (mc.grade.grade_math)", revised="mc.grade.revision_zone"))
    open(a.out.removesuffix(".json") + ".summary.json", "w").write(json.dumps(summ, indent=1))
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
