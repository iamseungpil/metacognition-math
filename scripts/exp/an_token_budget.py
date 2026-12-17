"""Accuracy at an equal test-token budget, from existing eval outputs (no generation).

Answer at budget B = the last \\boxed{} that is complete within the first B tokens of the text (cut and grade; same
grader as summary.json). B = 38912 (the eval max_tokens) must reproduce summary.json acc (column "check").
Also printed: accuracy of the first boxed answer, median tokens to the first box, median and mean total tokens,
share of rows with 2+ different boxed answers, share of rows whose token count equals the recorded n_tok (+-2).
(12-13: replaces the old lower bound "correct AND n_tok <= B", which undercounts rows that answered before B.)

usage: an_token_budget.py PREFIX LABEL=NAME [LABEL=NAME ..] [--out DIR] [--tok tokenizer.json]
  PREFIX = eval dir prefix (f4bb_ = 4 samples, fbb_ = 16 samples); NAME = eval name with the step, e.g. W_rlbt_s3_step20
  /hdd_data/seungpil/envs/simplerl/bin/python scripts/exp/an_token_budget.py f4bb_ RLBT=W_rlbt_s3_step20 RLRT=pub_W200_rlrt_s3_step20
Run with CUDA_VISIBLE_DEVICES="" TOKENIZERS_PARALLELISM=false. Writes DIR/cut_<PREFIX><NAME>.json (per row) and DIR/cut_table.tsv (appended).
"""
import argparse, bisect, json, os, statistics as st, sys, time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from mc.grade import answer_part, boxed_spans, grade_math  # noqa: E402

EV = __import__("os").environ.get("RLBT_EVAL") or "/hdd_data/seungpil/scratch/eval"
SETS = ["aime24", "aime25", "aime26", "hmmt25", "hmmt26"]
BUDGETS = [4096, 8192, 12288, 16384, 20480, 26624, 38912]
TOKF = (__import__("os").environ.get("RLBT_MODELS") or "/hdd_data/seungpil/scratch/models") + "/Qwen3-4B-Instruct-2507/tokenizer.json"
TOK = None


def one(arg):
    global TOK
    r, tokf = arg
    if TOK is None:
        from tokenizers import Tokenizer
        TOK = Tokenizer.from_file(tokf)
    t, gold = str(r.get("text") or ""), str(r.get("gold") or "")
    ends = [e for _, e in TOK.encode(t, add_special_tokens=False).offsets]
    n, sp, memo, ans = len(ends), boxed_spans(t), {}, len(t) - len(answer_part(t))   # ans: thinking runs are graded only after </think>

    def ok(c):
        if c not in memo:
            memo[c] = bool(grade_math("\\boxed{" + c + "}", gold))
        return memo[c]

    acc = {}
    for b in BUDGETS:
        cut = len(t) if n <= b else ends[b - 1]
        s = [c for c, b0, e in sp if b0 >= ans and e <= cut]
        acc[b] = int(ok(s[-1])) if s else 0
    return {"n": n, "n_rec": int(r.get("n_tok") or 0), "acc": acc, "nbox": len(sp), "ndist": len({c for c, _, _ in sp}),
            "first_tok": bisect.bisect_right(ends, sp[0][2]) if sp else None, "first_ok": int(ok(sp[0][0])) if sp else 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix"); ap.add_argument("arms", nargs="+")
    ap.add_argument("--out", default="/hdd_data/seungpil/scratch/analysis/token_budget_1213"); ap.add_argument("--tok", default=TOKF)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    print(f"accuracy if the answer is cut at B tokens (5-set mean), eval prefix {a.prefix}")
    print(f"{'arm':12s}| " + " ".join(f"{b // 1024:>5}k" for b in BUDGETS)
          + " | first-answer acc | tokens to first box (median) | total tokens median / mean | rows with 2+ answers | n_tok match | check")
    tsv = open(os.path.join(a.out, "cut_table.tsv"), "a")
    with ProcessPoolExecutor(24) as ex:
        for lab, name in (x.split("=", 1) for x in a.arms):
            miss = [s for s in SETS if not os.path.exists(f"{EV}/{a.prefix}{name}_{s}/summary.json")]
            if miss:
                print(f"{lab:12s}| not complete: missing {' '.join(miss)}"); continue
            cf = os.path.join(a.out, f"cut_{a.prefix}{name}.json")
            if os.path.exists(cf):   # per-row results are kept: a second call only prints
                per = {s: [dict(x, acc={int(k): v for k, v in x["acc"].items()}) for x in v] for s, v in json.load(open(cf))["per_set"].items()}
            else:
                per = {}
                for s in SETS:
                    rows = [json.loads(l) for l in open(f"{EV}/{a.prefix}{name}_{s}/texts.jsonl")]
                    per[s] = list(ex.map(one, [(r, a.tok) for r in rows], chunksize=8))
            m = {b: sum(sum(x["acc"][b] for x in per[s]) / len(per[s]) for s in SETS) / 5 for b in BUDGETS}
            allr = [x for s in SETS for x in per[s]]
            fa = sum(sum(x["first_ok"] for x in per[s]) / len(per[s]) for s in SETS) / 5
            ft = [x["first_tok"] for x in allr if x["first_tok"] is not None]
            summ = sum(json.load(open(f"{EV}/{a.prefix}{name}_{s}/summary.json"))["acc"] for s in SETS) / 5
            ns = [x["n"] for x in allr]
            match = sum(abs(x["n"] - x["n_rec"]) <= 2 for x in allr) / len(allr)
            two = sum(x["ndist"] >= 2 for x in allr) / len(allr)
            print(f"{lab:12s}| " + " ".join(f"{m[b]:.3f}" for b in BUDGETS)
                  + f" | {fa:.3f} | {st.median(ft):.0f} | {st.median(ns):.0f} / {sum(ns) / len(ns):.0f} | {two:.3f} | {match:.3f} | {summ:.3f}")
            if not os.path.exists(cf):
                json.dump({"per_set": per}, open(cf, "w"))
            tsv.write("\t".join([time.strftime("%m-%d %H:%M"), a.prefix, lab, name] + [f"{m[b]:.4f}" for b in BUDGETS]
                                + [f"{fa:.4f}", f"{st.median(ft):.0f}", f"{st.median(ns):.0f}", f"{sum(ns) / len(ns):.0f}", f"{two:.4f}", f"{summ:.4f}"]) + "\n")


if __name__ == "__main__":
    main()
