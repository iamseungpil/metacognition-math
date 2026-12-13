#!/usr/bin/env python
r"""a260 (12-10) guess-resolve check, eval-only (adapted from a259).

f_TdecayB0r_s3_step20_<set> rollouts with a final \boxed. G = phrase (GUESS_RE, case-insensitive) within 2,500 chars
before the final box; C = equal-size random sample (seed 0) of boxed rollouts without the phrase. Cut each rollout
right after the line holding its last box (a run of repeated identical boxes at the end counts as one: cut after the
first box of that run), append a suffix, continue once with the eval sampling (T .7, top-p .8, top-k 20),
<= 12,288 new tokens. Grade the last box of the continuation with mc.grade (no box -> keep original answer, flagged).
usage: a260_guess_resolve.py [--dry N]   (--dry: no vLLM, build prompts for N rows, print tails)
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path("/home/ubuntu/seungpil/metacognition-math")
sys.path.insert(0, str(ROOT))
from mc import context as ctx  # noqa: E402
from mc.grade import boxed_spans, grade_math  # noqa: E402
from mc.rollout import load_problems  # noqa: E402

EV = Path("/hdd_data/seungpil/scratch/eval")
NAME = "TdecayB0r_s3_step20"
SETS = {"aime24": "hf:HuggingFaceH4/aime_2024:train", "aime25": "hf:math-ai/aime25:test",
        "aime26": "hf:MathArena/aime_2026:train", "hmmt25": "hf:MathArena/hmmt_feb_2025:train",
        "hmmt26": "hf:MathArena/hmmt_feb_2026:train"}
GUESS_RE = re.compile(r"after (some )?research|I recall|known result|known problem|well-known|it is known|by symmetry"
                      r"|I think the answer|likely (the )?answer|guess|standard result|similar problem", re.I)
WINDOW = 2500
SUFFIX = {"a": "\n\nWait — I did not actually derive that answer; I guessed it. Let me solve the problem again from "
               "the start with a different approach and get the answer by real computation.\n\n",
          "b": "\n\nWait — let me check that answer again.\n\n",
          "c": "\n\nWait —"}
MAX_NEW = 12288
REPEAT_GAP = 400   # boxes with the same content and < this many chars between them = one repeated tail
OUT = Path("/hdd_data/seungpil/scratch/analysis/guess_resolve_1210")


def _g(args):
    return bool(grade_math(*args))


def cut_after_last_box(text: str, spans) -> str:
    k = len(spans) - 1
    while k > 0 and spans[k - 1][0] == spans[k][0] and spans[k][1] - spans[k - 1][2] < REPEAT_GAP:
        k -= 1
    end = spans[k][2]
    nl = text.find("\n", end)
    return text if nl < 0 else text[:nl]


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", type=int, default=0); a = ap.parse_args()
    meta = json.loads((EV / f"f_{NAME}_aime24" / "meta.json").read_text())
    model = meta["model_path"]
    rows = []
    for s, ds in SETS.items():
        probs = load_problems(ds)
        for r in map(json.loads, open(EV / f"f_{NAME}_{s}" / "texts.jsonl")):
            pid = int(r["problem_id"])
            assert str(probs[pid]["gold"]) == str(r["gold"]), (s, pid)
            t = r["text"]; sp = boxed_spans(t)
            row = {"set": s, "pid": pid, "gold": str(r["gold"]), "problem": probs[pid]["problem"], "text": t,
                   "boxed": bool(sp), "guess": False, "phrase": None, "kept": None}
            if sp:
                m = list(GUESS_RE.finditer(t[max(0, sp[-1][1] - WINDOW): sp[-1][1]]))
                row["guess"] = bool(m); row["phrase"] = m[-1].group(0) if m else None
                row["kept"] = cut_after_last_box(t, sp)
            rows.append(row)
    with ProcessPoolExecutor(16) as ex:
        orig = list(ex.map(_g, [(r["text"], r["gold"]) for r in rows], chunksize=32))
    for r, o in zip(rows, orig):
        r["orig"] = o
    G = [i for i, r in enumerate(rows) if r["guess"]]
    nog = [i for i, r in enumerate(rows) if r["boxed"] and not r["guess"]]
    C = random.Random(0).sample(nog, len(G))
    byp = defaultdict(list)
    for r in rows:
        byp[(r["set"], r["pid"])].append(r["orig"])
    mixed = {k for k, v in byp.items() if any(v) and not all(v)}
    print(f"[a260] rows={len(rows)} G={len(G)} (acc {sum(rows[i]['orig'] for i in G) / max(len(G), 1):.3f}) "
          f"no-phrase boxed={len(nog)} C={len(C)} mixed problems={len(mixed)} model={model}", flush=True)

    from transformers import AutoConfig, AutoTokenizer  # noqa: PLC0415
    tok = AutoTokenizer.from_pretrained(model)
    limit = int(AutoConfig.from_pretrained(model).max_position_embeddings)
    enc = lambda t: tok.encode(t, add_special_tokens=False)  # noqa: E731
    jobs, skips = [], defaultdict(int)   # (group, row idx, suffix, prompt ids)
    for grp, idxs, sfx in (("G", G, "abc"), ("C", C, "ab")):
        for i in idxs:
            r = rows[i]
            base = enc(ctx.turn1_prompt(tok, r["problem"])) + enc(r["kept"])
            for x in sfx:
                ids = base + enc(SUFFIX[x])
                if len(ids) + MAX_NEW > limit:
                    skips[f"{grp}/{x}"] += 1
                    continue
                jobs.append((grp, i, x, ids))
    print(f"[a260] context limit={limit} prompts={len(jobs)} skips={dict(skips)} "
          + json.dumps({f"{g}/{x}": sum(1 for j in jobs if j[0] == g and j[2] == x) for g in "GC" for x in "abc"}),
          flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.dry:
        for j in jobs[:a.dry]:
            r = rows[j[1]]
            print(f"--- {j[0]}/{j[2]} {r['set']} p{r['pid']} phrase={r['phrase']!r} len={len(j[3])} "
                  f"cut_chars={len(r['text']) - len(r['kept'])} tail:\n" + repr(tok.decode(j[3])[-250:]))
        return

    from vllm import LLM, SamplingParams  # noqa: PLC0415
    mx = max(len(j[3]) for j in jobs) + MAX_NEW
    llm = LLM(model=model, dtype="bfloat16", seed=0, gpu_memory_utilization=0.85, max_model_len=min(limit, mx),
              enable_prefix_caching=True)
    sp = SamplingParams(temperature=meta["temperature"], top_p=meta["top_p"], top_k=meta["top_k"], max_tokens=MAX_NEW,
                        seed=0)
    outs = llm.generate([{"prompt_token_ids": j[3]} for j in jobs], sp)
    conts = [o.outputs[0].text for o in outs]
    ntok = [len(o.outputs[0].token_ids) for o in outs]
    with ProcessPoolExecutor(16) as ex:
        newok = list(ex.map(_g, [(c, rows[j[1]]["gold"]) for c, j in zip(conts, jobs)], chunksize=8))
    res = []
    with open(OUT / "rows.jsonl", "w") as f:
        for (g, i, x, _), c, n, ok in zip(jobs, conts, ntok, newok):
            r = rows[i]; nb = bool(boxed_spans(c))
            d = {"group": g, "suffix": x, "i": i, "set": r["set"], "pid": r["pid"], "gold": r["gold"],
                 "phrase": r["phrase"], "orig": r["orig"], "new_box": nb, "after": ok if nb else r["orig"],
                 "new_answer": boxed_spans(c)[-1][0] if nb else None, "cont_tokens": n,
                 "mixed": (r["set"], r["pid"]) in mixed, "cont": c}
            res.append(d); f.write(json.dumps(d, ensure_ascii=False) + "\n")

    def acc(xs):
        return round(sum(xs) / len(xs), 4) if xs else None

    def stats(xs):
        return {"n": len(xs), "orig_acc": acc([d["orig"] for d in xs]), "after_acc": acc([d["after"] for d in xs]),
                "wrong_to_right": sum(1 for d in xs if not d["orig"] and d["after"]),
                "right_to_wrong": sum(1 for d in xs if d["orig"] and not d["after"]),
                "no_new_box_share": acc([not d["new_box"] for d in xs]),
                "median_cont_tokens": statistics.median([d["cont_tokens"] for d in xs]) if xs else None}
    out = {"model": model, "sampling": {k: meta[k] for k in ("temperature", "top_p", "top_k")}, "max_new": MAX_NEW,
           "suffixes": SUFFIX, "rows": len(rows), "n_G": len(G), "n_C": len(C), "n_no_phrase_boxed": len(nog),
           "skips": dict(skips), "context_limit": limit, "n_mixed_problems": len(mixed), "all": {}, "mixed": {}}
    for g in "GC":
        for x in "abc":
            xs = [d for d in res if d["group"] == g and d["suffix"] == x]
            if xs:
                out["all"][f"{g}/{x}"] = stats(xs)
                out["mixed"][f"{g}/{x}"] = stats([d for d in xs if d["mixed"]])
    ga = {d["i"]: d["after"] for d in res if d["group"] == "G" and d["suffix"] == "a"}
    per_set = lambda f: {s: acc([f(i) for i, r in enumerate(rows) if r["set"] == s]) for s in SETS}  # noqa: E731
    fo = lambda i: rows[i]["orig"]  # noqa: E731
    fa = lambda i: ga.get(i, rows[i]["orig"])  # noqa: E731
    out["five_set_acc"] = {"original": {"pooled": acc([fo(i) for i in range(len(rows))]), **per_set(fo)},
                           "G_takes_suffix_a": {"pooled": acc([fa(i) for i in range(len(rows))]), **per_set(fa)}}
    (OUT / "result.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("[a260] done ->", OUT / "result.json", json.dumps(out["all"]), json.dumps(out["five_set_acc"]), flush=True)


if __name__ == "__main__":
    main()
