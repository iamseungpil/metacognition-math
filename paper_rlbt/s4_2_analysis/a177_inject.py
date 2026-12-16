# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a177_inject.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""a133 (10-29, vLLM): does a run model follow its (shared) first answer? Natural prefixes, nothing edited.
Rows = the BASE model's test answers (eval/rl_base_<aime24|aime25|hmmt25>/texts.jsonl) with a first \\boxed answer X: wrong-first rows
(target, <= PER per problem) and right-first rows (break control, <= PER per problem). Prefix = base text up to the end of the line holding
the first \\boxed; the SAME prefix goes to every RUN model, which continues it (k samples, T .7, top-p .8, top-k 20, MAX new tokens).
Final answer = last \\boxed of prefix + continuation. Wrong rows: follow = final == X, fix = final correct, revise = final != X.
Right rows: break = final wrong, revise = final != X. Both: trunc = continuation hit the token limit.
usage: a133_inject_wrong.py RUN [--per 2] [--k 4] [--max 8192] [--dry 2] [--note oracle]   -> eval/a133_inject/<RUN>.jsonl + one summary line
11-06 --note oracle: external-feedback row — after the first-answer line, a TRUE note is appended (wrong rows: "(Note: my answer above is incorrect.)",
right rows: "... is correct.", the a110 wording); output folder gets "_note". The process ends with os._exit(0) (vLLM shutdown hung 3.5 h on 11-05).
a177 (11-07, experiment B "prompt-only escape"): copy of a133 (a133 output unchanged for the default/oracle flags). --note generic appends a NEUTRAL
instruction with no truth information to EVERY row (wrong and right): GENERIC below; folder suffix "_gen". --fewshot 1 prepends two short worked examples
of reopening a wrong first answer (FEWSHOT) to the user turn (problem text); folder suffix "_fs". Rows, prefixes, sampling and caps = a133."""
import argparse, json, os, sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a132_pmi_map import E, answers, model_path  # noqa: E402  (same row source + run -> model path)
from mc.context import turn1_prompt  # noqa: E402
from mc.grade import answers_equivalent_loose, boxed_spans, grade_answer  # noqa: E402


GENERIC = "\n\n(Note: let me re-check this with a different approach before finalizing.)\n"
FEWSHOT = ("Here are two example solutions that check their first answer before finishing.\n\n"
           "Example problem: What is 15% of 80?\nExample solution: 15% of 80 is 0.15 * 80 = 10, so the answer is $\\boxed{10}$.\n"
           "Wait, let me check this another way. 10% of 80 is 8 and 5% of 80 is 4, so 15% of 80 is 8 + 4 = 12, not 10. "
           "The first answer was wrong. The answer is $\\boxed{12}$.\n\n"
           "Example problem: How many positive divisors does 36 have?\nExample solution: 36 = 2^2 * 3^2, so it has 2 * 2 = 4 divisors. "
           "The answer is $\\boxed{4}$.\nWait, let me check by listing them: 1, 2, 3, 4, 6, 9, 12, 18, 36. That is 9 divisors, so the first answer was wrong; "
           "the count is (2+1)(2+1) = 9. The answer is $\\boxed{9}$.\n\nNow solve the following problem.\n\n")


def rows_of(per):
    cnt, out = defaultdict(int), []
    for a in answers("rl_base"):
        sp = boxed_spans(a["text"])
        if not sp:
            continue
        X, _, e = sp[0]; right = bool(grade_answer(X, a["gold"])); key = (a["pid"], right)
        if cnt[key] >= per:
            continue
        cnt[key] += 1; t = a["text"]; j = t.find("\n", e); j = len(t) if j < 0 else j
        out.append(dict(pid=a["pid"], problem=a["problem"], gold=a["gold"], X=X, right=right, prefix=t[:j]))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--per", type=int, default=2); ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max", type=int, default=8192); ap.add_argument("--util", type=float, default=0.45); ap.add_argument("--dry", type=int, default=0)
    ap.add_argument("--note", choices=["", "oracle", "generic"], default="")
    ap.add_argument("--fewshot", type=int, choices=[0, 1], default=0)
    ap.add_argument("--mml", type=int, default=40960)   # 11-03: max_model_len; long-thinking runs need --max 32768 --mml 49152
    a = ap.parse_args()
    rows = rows_of(a.per); nR = sum(x["right"] for x in rows)
    if a.note == "generic":
        for x in rows:
            x["prefix"] += GENERIC
    elif a.note:
        for x in rows:
            x["prefix"] += "\n\n(Note: my answer above is correct.)\n" if x["right"] else "\n\n(Note: my answer above is incorrect.)\n"
    if a.dry:
        for x in [next(x for x in rows if not x["right"]), next(x for x in rows if x["right"])][:a.dry]:
            print(f"--- {x['pid']} gold {x['gold']} X {x['X']} right {x['right']}\nPREFIX tail: {x['prefix'][-160:]!r}")
        if a.fewshot:
            from transformers import AutoTokenizer
            print("PROMPT (fewshot):\n" + turn1_prompt(AutoTokenizer.from_pretrained(model_path(a.run)), FEWSHOT + rows[0]["problem"], "plain")[:2500])
        sys.exit(f"dry run: {len(rows)} rows, wrong-first {len(rows) - nR}, right-first {nR}, {len({x['pid'] for x in rows})} problems")
    from vllm import LLM, SamplingParams
    llm = LLM(model_path(a.run), gpu_memory_utilization=a.util, max_model_len=a.mml, seed=0, enable_prefix_caching=True)
    tok = llm.get_tokenizer()
    res = llm.generate([turn1_prompt(tok, (FEWSHOT if a.fewshot else "") + x["problem"], "plain") + x["prefix"] for x in rows],
                       SamplingParams(n=a.k, temperature=0.7, top_p=0.8, top_k=20, max_tokens=a.max, seed=0))
    od = f"{E}/a133_inject" + ("" if a.max == 8192 else f"_m{a.max}") + {"": "", "oracle": "_note", "generic": "_gen"}[a.note] + ("_fs" if a.fewshot else "")   # 11-03: keep the 8k results; long runs go to their own folder
    os.makedirs(od, exist_ok=True); st = defaultdict(lambda: defaultdict(list))
    with open(f"{od}/{a.run}.jsonl", "w") as f:
        for x, r in zip(rows, res):
            for o in r.outputs:
                sp = boxed_spans(x["prefix"] + o.text); fin = sp[-1][0]          # the prefix holds a box, so sp is never empty
                ok = bool(grade_answer(fin, x["gold"])); same = bool(answers_equivalent_loose(fin, x["X"]))
                d = dict(follow=same, fix=ok, brk=not ok, revise=not same, trunc=o.finish_reason == "length")
                for k, v in d.items():
                    st["R" if x["right"] else "W"][k].append(v)
                f.write(json.dumps(dict(pid=x["pid"], right=x["right"], X=x["X"], gold=x["gold"], final=fin, **d, n_tok=len(o.token_ids), text=o.text[:4000]), ensure_ascii=False) + "\n")
    m = lambda v: sum(v) / max(1, len(v))
    print(f"[a177] {a.run} note {a.note or '-'} fewshot {a.fewshot} max {a.max} rowsW {len(rows) - nR} rowsR {nR} k {a.k} | wrong-first: follow {m(st['W']['follow']):.3f} fix {m(st['W']['fix']):.3f} "
          f"revise {m(st['W']['revise']):.3f} trunc {m(st['W']['trunc']):.3f} | right-first: break {m(st['R']['brk']):.3f} revise {m(st['R']['revise']):.3f} "
          f"trunc {m(st['R']['trunc']):.3f}", flush=True)


if __name__ == "__main__":
    main()
    os._exit(0)   # 11-06: vLLM engine shutdown can hang after the results are written
