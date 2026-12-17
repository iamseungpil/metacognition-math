"""Where must a first attempt end so that a model has something to learn after it? One GPU. usage: cut_check.py MODEL off|on OUT_DIR [--n 253] [--gen DIR]
Each problem is solved once (or read from --gen, thinking runs), cut in one of the ways below, and continued 8 times (at most 7,168 tokens).
  box   after the first boxed answer (the 4B recipe)      wait  the same + "\\n\\nWait,"      half  at the line end nearest to the middle of the solution before its first box
  said  thinking runs: after the first "answer is N" inside the thinking block
Printed per cut: continuations of 100+ tokens, groups of 8 with both right and wrong answers (GRPO learns only from these), right share after a wrong / right whole solution."""
import argparse, collections, glob, json, os, re, statistics as st, sys  # noqa: E401
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("think", choices=["off", "on"]); ap.add_argument("out")  # noqa: E702
ap.add_argument("--n", type=int, default=253); ap.add_argument("--gen", default=""); a = ap.parse_args()  # noqa: E702
os.environ.update(PROMPT_VARIANT="base_boxed", MC_THINK="1" if a.think == "on" else "0")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pandas as pd  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

from mc import context as ctx  # noqa: E402
from mc.grade import answer_part, boxed_answer, first_spans, grade_answer, think_part  # noqa: E402

SAID = re.compile(r"(?i)answer\s+(?:is|would be|should be|must be)\s*:?\s*[\$\\\(\*\s]*-?\d[^\s.,$]*")
T = dict(temperature=.6, top_p=.95) if a.think == "on" else dict(temperature=.7, top_p=.8)
right = lambda t, g: bool(grade_answer(boxed_answer(answer_part(t)) or "", str(g)))   # noqa: E731


def half(t):
    sp = first_spans(t); body = t[:sp[0][1]] if sp else t; k = body.find("\n", len(body) // 2)  # noqa: E702
    return body[:k + 1] if 0 < k < len(body) - 1 else None


def said(t):
    m = SAID.search(think_part(t)); return t[:m.end()] if m else None  # noqa: E702


CUTS = {"said": said} if a.think == "on" else {
    "box": lambda t: t[:first_spans(t)[0][2]] if first_spans(t) else None,
    "wait": lambda t: t[:first_spans(t)[0][2]] + "\n\nWait," if first_spans(t) else None, "half": half}
pool = pd.read_parquet(Path(os.environ["RLBT_DATA"]) / "std3200/check_q17k/pool.parquet").head(a.n); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)  # noqa: E702
llm = LLM(a.model, dtype="bfloat16", seed=11, gpu_memory_utilization=.8, max_model_len=40960, enable_prefix_caching=True); tok = llm.get_tokenizer()  # noqa: E702
if a.gen:
    g = {r["uid"]: r["texts"][0] for f in glob.glob(a.gen + "/*.jsonl") for r in map(json.loads, open(f))}; whole = [g[u] for u in pool.uid]  # noqa: E702
else:
    whole = [r.outputs[0].text for r in llm.generate([ctx.turn1_prompt(tok, p) for p in pool.problem], SamplingParams(max_tokens=16384, top_k=20, seed=11, **T))]
ok = [right(t, g) for t, g in zip(whole, pool.gold)]
print(f"[cut] {a.model.split('/')[-1]} thinking {a.think}: {len(whole)} solutions, right {sum(ok) / len(ok):.3f}, with a box {sum(bool(first_spans(t)) for t in whole) / len(whole):.3f}", flush=True)
for name, cut in CUTS.items():
    rows = [(i, c) for i, t in enumerate(whole) if (c := cut(t))]
    res = llm.generate([ctx.turn1_prompt(tok, pool.problem[i]) + c for i, c in rows], SamplingParams(n=8, max_tokens=7168, top_k=20, seed=12, **T))
    by, ln, keep = collections.defaultdict(list), [], []
    for (i, c), r in zip(rows, res):
        for o in r.outputs:
            by[i].append(right(c + o.text, pool.gold[i])); ln.append(len(o.token_ids)); keep.append(dict(i=i, cut=c[-200:], text=o.text, ok=by[i][-1]))  # noqa: E702
    (out / f"{a.think}_{name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in keep))
    share = lambda want: [x for i, v in by.items() if ok[i] == want for x in v]   # noqa: E731
    w, rr = share(False), share(True)
    print(f"[cut]   {name:4s} rows {len(rows)} | 100+ tokens {sum(x >= 100 for x in ln) / len(ln):.3f}, median {st.median(ln):.0f}, cut at the limit {sum(x >= 7168 for x in ln) / len(ln):.3f} | mixed groups {sum(0 < sum(v) < len(v) for v in by.values()) / len(by):.3f}"
          f" | right after a wrong solution {sum(w) / max(1, len(w)):.3f}, after a right one {sum(rr) / max(1, len(rr)):.3f}", flush=True)
