#!/usr/bin/env python
r"""a259 (12-10) force-commit check, eval-only.

For f_TdecayB0r_s3_step20_<set> rollouts with no \boxed (run to the 38,912 cap): rebuild the eval prompt
(mc.context.turn1_prompt, PROMPT_VARIANT from env like a232b), put the rollout (cut to full / 16k / 8k tokens)
as the start of the assistant turn, append FORCE, greedy-continue <= 48 tokens, grade with mc.grade (same grader
as mc.eval). Control: equal-size random sample (seed 0) of answered rollouts, forced at 8k / 16k only where the
first \boxed comes after the cut; compared with those rows' real final accuracy.
usage: a259_force_commit.py [--dry N]   (--dry: no vLLM, build prompts for N rows, print tails)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path("/home/ubuntu/seungpil/metacognition-math")
sys.path.insert(0, str(ROOT))
from mc import context as ctx  # noqa: E402
from mc.grade import boxed_answer, grade_answer, grade_math  # noqa: E402
from mc.rollout import load_problems  # noqa: E402

EV = Path("/hdd_data/seungpil/scratch/eval")
NAME = "TdecayB0r_s3_step20"
SETS = {"aime24": "hf:HuggingFaceH4/aime_2024:train", "aime25": "hf:math-ai/aime25:test",
        "aime26": "hf:MathArena/aime_2026:train", "hmmt25": "hf:MathArena/hmmt_feb_2025:train",
        "hmmt26": "hf:MathArena/hmmt_feb_2026:train"}
FORCE = "\n\nI must stop here and commit. Based on the work above, the final answer is \\boxed{"
CUTS = {"full": None, "16k": 16384, "8k": 8192}
OUT = Path("/hdd_data/seungpil/scratch/analysis/force_commit_1210")


def _g(args):
    return bool(grade_math(*args))


def _extract(cont: str) -> str:
    a = boxed_answer("\\boxed{" + cont)
    return (a if a is not None else cont.split("\n")[0].rstrip("}$ .")).strip()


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
            rows.append({"set": s, "pid": pid, "gold": str(r["gold"]), "problem": probs[pid]["problem"],
                         "text": r["text"], "n_tok": int(r["n_tok"]), "has_box": "\\boxed" in r["text"]})
    with ProcessPoolExecutor(16) as ex:
        orig = list(ex.map(_g, [(r["text"], r["gold"]) for r in rows], chunksize=32))
    for r, o in zip(rows, orig):
        r["orig"] = o
    una = [i for i, r in enumerate(rows) if not r["has_box"]]
    ans = [i for i, r in enumerate(rows) if r["has_box"]]
    ctrl = random.Random(0).sample(ans, len(una))
    print(f"[a259] rows={len(rows)} unanswered={len(una)} control={len(ctrl)} model={model}", flush=True)

    from transformers import AutoTokenizer  # noqa: PLC0415
    tok = AutoTokenizer.from_pretrained(model)
    enc = lambda t: tok.encode(t, add_special_tokens=False)  # noqa: E731
    force_ids = enc(FORCE)
    jobs = []   # (kind, row idx, cut name, prompt ids)
    for kind, idxs, cuts in (("una", una, ("full", "16k", "8k")), ("ctrl", ctrl, ("16k", "8k"))):
        for i in idxs:
            r = rows[i]; ids = enc(r["text"]); p_ids = enc(ctx.turn1_prompt(tok, r["problem"]))
            fb = len(enc(r["text"][:r["text"].find("\\boxed")])) if r["has_box"] else None
            for c in cuts:
                n = CUTS[c]
                if kind == "ctrl" and fb <= n:
                    continue
                jobs.append((kind, i, c, p_ids + (ids if n is None else ids[:n]) + force_ids))
    print(f"[a259] forced prompts={len(jobs)} " + json.dumps({f"{k}/{c}": sum(1 for j in jobs if j[0] == k and j[2] == c)
                                                              for k in ("una", "ctrl") for c in CUTS}), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.dry:
        for j in jobs[:a.dry]:
            print(f"--- {j[0]} {rows[j[1]]['set']} p{rows[j[1]]['pid']} cut={j[2]} len={len(j[3])} tail:\n"
                  + repr(tok.decode(j[3])[-200:]))
        return

    from vllm import LLM, SamplingParams  # noqa: PLC0415
    mx = max(len(j[3]) for j in jobs) + 64
    llm = LLM(model=model, dtype="bfloat16", seed=0, gpu_memory_utilization=0.85, max_model_len=max(mx, 8192),
              enable_prefix_caching=True)
    outs = llm.generate([{"prompt_token_ids": j[3]} for j in jobs], SamplingParams(temperature=0.0, max_tokens=48))
    res = []
    for (kind, i, c, _), o in zip(jobs, outs):
        cont = o.outputs[0].text; fa = _extract(cont)
        res.append({"kind": kind, "i": i, "cut": c, "cont": cont, "answer": fa,
                    "ok": bool(grade_answer(fa, rows[i]["gold"]))})
    with open(OUT / "forced_rows.jsonl", "w") as f:
        for x in res:
            r = rows[x["i"]]
            f.write(json.dumps({**x, "set": r["set"], "pid": r["pid"], "gold": r["gold"], "n_tok": r["n_tok"],
                                "orig": r["orig"]}) + "\n")

    def acc(xs):
        return round(sum(xs) / len(xs), 4) if xs else None
    by = defaultdict(dict)
    for x in res:
        by[(x["kind"], x["cut"])][x["i"]] = x["ok"]
    out = {"model": model, "force_suffix": FORCE, "rows": len(rows), "n_unanswered": len(una), "n_control": len(ctrl),
           "unanswered_orig_acc": acc([rows[i]["orig"] for i in una]), "forced_acc_unanswered": {}, "five_set_acc": {}}
    per_set = lambda ok: {s: acc([ok(i) for i, r in enumerate(rows) if r["set"] == s]) for s in SETS}  # noqa: E731
    out["five_set_acc"]["original"] = {"pooled": acc([r["orig"] for r in rows]), **per_set(lambda i: rows[i]["orig"])}
    for c in ("full", "16k", "8k"):
        d = by[("una", c)]
        out["forced_acc_unanswered"][c] = {"n": len(d), "acc": acc(list(d.values()))}
        f = lambda i, d=d: d.get(i, rows[i]["orig"])  # noqa: E731
        out["five_set_acc"][f"forced_{c}"] = {"pooled": acc([f(i) for i in range(len(rows))]), **per_set(f)}
    out["control"] = {c: {"n": len(by[("ctrl", c)]), "forced_acc": acc(list(by[("ctrl", c)].values())),
                          "real_final_acc_same_rows": acc([rows[i]["orig"] for i in by[("ctrl", c)]]),
                          "agree_forced_vs_real": acc([by[("ctrl", c)][i] == rows[i]["orig"] for i in by[("ctrl", c)]])}
                      for c in ("16k", "8k")}
    out["control"]["sample_real_final_acc_all"] = acc([rows[i]["orig"] for i in ctrl])
    cnt = defaultdict(list)
    for i in una:
        cnt[(rows[i]["set"], rows[i]["pid"])].append(i)
    top = sorted(cnt.items(), key=lambda kv: -len(kv[1]))[:10]
    out["top10_problems"] = []
    for (s, p), idx in top:
        allp = [i for i, r in enumerate(rows) if r["set"] == s and r["pid"] == p]
        fr = {x["cut"]: [] for x in res}
        for x in res:
            if x["kind"] == "una" and x["i"] in idx:
                fr[x["cut"]].append(x)
        out["top10_problems"].append({"set": s, "pid": p, "gold": rows[idx[0]]["gold"], "k": len(allp),
                                      "n_unanswered": len(idx), "orig_acc": acc([rows[i]["orig"] for i in allp]),
                                      **{f"forced_{c}_correct": sum(x["ok"] for x in fr.get(c, [])) for c in CUTS},
                                      **{f"forced_{c}_answers": [x["answer"] for x in fr.get(c, [])] for c in CUTS}})
    (OUT / "result.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("[a259] done ->", OUT / "result.json", json.dumps(out["forced_acc_unanswered"]), flush=True)


if __name__ == "__main__":
    main()
