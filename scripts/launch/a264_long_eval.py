#!/usr/bin/env python
r"""a264 (12-11) long-horizon eval-only probe: R-HORIZON (rh) + LongCoT-mini (lc), six models.

rh = R-HORIZON composed math (arXiv 2510.08189), released sets from HF meituan-longcat/R-HORIZON-{Math500,AIME24,AIME25}
     (local copy /hdd_data/seungpil/scratch/ext/rh_data). MATH500 n=1,2,4,8,16 (k=1); AIME24/25 n=1..5 (k=8).
     n>=2 prompt = their `input` verbatim (it carries the "### Final Answers / Problem k: \boxed{}" format);
     n=1 prompt = origin problem + the standard Qwen boxed line (their origin rows carry no answer format).
     Grading is local: "Problem k" -> \boxed{} association (their GPT-4.1 extractor is NOT used),
     answers graded with mc.grade.grade_answer (math_verify), all-or-nothing per composed problem.
lc = LongCoT-mini (arXiv 2604.14140) = the `easy` split of all five domains, k=1, their prompts verbatim (one user turn).
     Grading runs their programmatic verifiers (ext/longcot/src) in a separate venv (longcot_verify, rdkit + chess)
     with `python -I`; LLM fallbacks are replaced by a local recorder that returns False and logs why it was needed.
Gen: vLLM, plain chat prompt (user turn only), T=0.7 top-p 0.8 top-k 20, seed 11, max_new 65,536, resumable by item.
usage: a264_long_eval.py --bench rh|lc --model NAME | --dry | --summarize        (--lc-grade IN OUT: internal)
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import re
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = "/home/ubuntu/seungpil/metacognition-math"
M = "/hdd_data/seungpil/scratch/models/"
MODELS = {"base": M + "Qwen3-4B-Instruct-2507",
          "rlbt_s3": M + "merged_TdecayB0r_s3_step20_step20",
          "rlbt_s5": M + "merged_TdecayB0r_s5_step20_step20",
          "rlbt_s7": M + "merged_TdecayB0r_s7_step20_step20",
          "gate_s3": M + "merged_S1zgate_s3_step20_step20",
          "rlrt_s3": M + "merged_pub_r20kw_rlrt_s3_step60_step60"}
RH_DIR = Path("/hdd_data/seungpil/scratch/ext/rh_data")
LC_SRC = Path("/hdd_data/seungpil/scratch/ext/longcot/src")
LC_PY = "/hdd_data/seungpil/envs/longcot_verify/bin/python"
OUT = Path("/hdd_data/seungpil/scratch/analysis/long_eval_1211")
TMP = "/hdd_data/seungpil/tmp/long_eval"
MAX_NEW, PROMPT_MARGIN, SEED, CHUNK_SEQS = 65536, 16384, 11, 2400
RH_SETS = [("math500", "R-HORIZON-Math500/Math500", [1, 2, 4, 8, 16], 1),
           ("aime24", "R-HORIZON-AIME24/AIME24", [1, 2, 3, 4, 5], 8),
           ("aime25", "R-HORIZON-AIME25/AIME25", [1, 2, 3, 4, 5], 8)]
LC_DOMAINS = ("logic", "cs", "chemistry", "chess", "math")
BOXED_LINE = "Please reason step by step, and put your final answer within \\boxed{}."
LABEL_RE = re.compile(r"Problem\s*(\d+)", re.I)
FINAL_RE = re.compile(r"final\s+answers?", re.I)


# ---------------------------------------------------------------- items
def load_rh() -> list[dict]:
    items = []
    for name, pre, ns, k in RH_SETS:
        for n in ns:
            f = RH_DIR / (f"{pre}-origin.jsonl" if n == 1 else f"{pre}-combined-n{n}.jsonl")
            for line in open(f):
                r = json.loads(line)
                if n == 1:
                    golds, seeds, prompt = [r["target"][0]], [r["instanceId"]], r["input"].strip() + "\n\n" + BOXED_LINE
                else:
                    golds, seeds, prompt = r["target"][0].split(","), r["origin_instanceIds"], r["input"]
                    assert len(golds) == n == r["num_problems"] == len(seeds), (f, r["instanceId"])
                items.append({"key": f"{name}_n{n}_{r['instanceId']}", "set": name, "n": n, "k": k, "prompt": prompt,
                              "golds": [g.strip() for g in golds], "seeds": seeds})
    return items


def load_lc() -> list[dict]:
    items = []
    for d in LC_DOMAINS:
        for q in json.loads((LC_SRC / "data" / d / "easy.json").read_text())["questions"]:
            items.append({"key": f"lc_{d}_{q['question_id']}", "domain": d, "qid": str(q["question_id"]), "k": 1,
                          "template": q["problem"]["template"], "prompt": q["prompt"]})
    return items


LOADERS = {"rh": load_rh, "lc": load_lc}


def chat(tok, text: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)


# ---------------------------------------------------------------- R-HORIZON grading (local, no LLM extractor)
def rh_extract(text: str, n: int) -> dict[int, str]:
    r"""{problem k: boxed answer}. n=1: last \boxed. n>=2: inside the last "Final Answers" section, each \boxed is
    tied to the last "Problem k" label between the previous box and it; missing k are filled from the whole text
    (last labeled box wins); an unlabeled final section with exactly n boxes is read in order."""
    from mc.grade import boxed_spans  # noqa: PLC0415
    spans = boxed_spans(text)
    if n == 1:
        return {1: spans[-1][0]} if spans else {}

    def assoc(lo: int) -> dict[int, str]:
        out, prev = {}, lo
        for c, s, e in spans:
            if s < lo:
                continue
            labs = list(LABEL_RE.finditer(text, prev, s))
            if labs and 1 <= int(labs[-1].group(1)) <= n:
                out[int(labs[-1].group(1))] = c
            prev = e
        return out
    fm = list(FINAL_RE.finditer(text))
    lo = fm[-1].start() if fm else len(text)
    ans = assoc(lo) if fm else {}
    if not ans and fm:
        sec = [c for c, s, _ in spans if s >= lo]
        if len(sec) == n:
            ans = {i + 1: c for i, c in enumerate(sec)}
    if len(ans) < n:
        for k_, v in assoc(0).items():
            ans.setdefault(k_, v)
    return ans


def rh_grade(item: dict, g: dict) -> dict:
    from mc.grade import boxed_spans, grade_answer  # noqa: PLC0415
    n, text = item["n"], g["text"]
    ans = rh_extract(text, n)
    ok = [bool(ans.get(i + 1) is not None and "variable" not in ans[i + 1].lower()
               and grade_answer(ans[i + 1], gold)) for i, gold in enumerate(item["golds"])]
    fw = next((i + 1 for i, x in enumerate(ok) if not x), 0)
    return {"key": item["key"], "sample": g["sample"], "set": item["set"], "n": n, "seeds": item["seeds"],
            "n_tok": g["n_tok"], "truncated": g["truncated"], "n_box": len(boxed_spans(text)), "n_answered": len(ans),
            "pos_ok": ok, "all_ok": all(ok), "first_wrong": fw,
            "first_wrong_missing": bool(fw) and ans.get(fw) is None}


# ---------------------------------------------------------------- LongCoT grading (runs under LC_PY -I)
def lc_grade_main(inp: str, out: str) -> int:
    """Their verifiers via a synthetic `longcot` package (skips their __init__ -> no LLM client imports)."""
    import types  # noqa: PLC0415
    pkg = types.ModuleType("longcot"); pkg.__path__ = [str(LC_SRC)]; sys.modules["longcot"] = pkg
    from longcot._types import ChemistryFallbackResult, ChemistryVerifyOptions, MathFallbackResult  # noqa: PLC0415
    from longcot._types import MathVerifyOptions, Question, VerifyOptions  # noqa: PLC0415
    from longcot._verifier import verify  # noqa: PLC0415
    from longcot._verify import _chemistry, _fallback, _math  # noqa: PLC0415

    def _no_net(**_):
        raise RuntimeError("network LLM fallback disabled in a264")
    for mod in (_fallback, _math, _chemistry):
        mod.call_gemini_json = _no_net
    note = {}

    def math_rec(*, question, expected, predicted, model, timeout_s):  # noqa: ARG001
        parts = _math._extract_predicted_math_components(predicted)
        note["fb"] = "no_extract" if parts is None else _math._compare_components(_math._answer_components(question.answer), parts)
        return MathFallbackResult(equivalent=False, reason="local")

    def chem_rec(*, question, response, model, timeout_s):  # noqa: ARG001
        note["fb"] = "no_extract" if _chemistry._extract_smiles_candidate(response) is None else "smiles_mismatch"
        return ChemistryFallbackResult(smiles=None, reason="local")
    opts = VerifyOptions(math=MathVerifyOptions(enable_fallback=True, fallback_judge=math_rec, fallback_max_retries=0),
                         chemistry=ChemistryVerifyOptions(enable_fallback=True, fallback_judge=chem_rec,
                                                          fallback_max_retries=0))
    qs = {}  # same fields as their _loader._load_file, read from the same easy.json files
    for d in LC_DOMAINS:
        for q in json.loads((LC_SRC / "data" / d / "easy.json").read_text())["questions"]:
            qs[f"lc_{d}_{q['question_id']}"] = Question(question_id=str(q["question_id"]), domain=d, difficulty="easy",
                                                        prompt=q["prompt"], problem=q.get("problem"), answer=q.get("answer"))

    def _alarm(*_):
        raise TimeoutError
    signal.signal(signal.SIGALRM, _alarm)
    with open(out, "w") as fo:
        for line in open(inp):
            g = json.loads(line); q = qs[g["key"]]; note.clear(); err = ""
            signal.alarm(60)
            try:
                ok = bool(verify(q, g["text"], options=opts))
            except TimeoutError:
                ok, err = False, "timeout"
            except Exception as e:  # noqa: BLE001
                ok, err = False, f"error:{type(e).__name__}"
            finally:
                signal.alarm(0)
            fb = note.get("fb", "")
            fo.write(json.dumps({"key": g["key"], "sample": g["sample"], "domain": q.domain,
                                 "template": q.problem["template"], "n_tok": g["n_tok"], "truncated": g["truncated"],
                                 "correct": ok, "fallback": fb, "err": err,
                                 "ungradable": err != "" or fb in ("no_extract", "unresolved", "textual")}) + "\n")
    return 0


def lc_grade(gens_path: Path, out_path: Path) -> None:
    env = {"PATH": "/usr/bin:/bin", "HOME": TMP, "TMPDIR": TMP, "LANG": "C.UTF-8", "CUDA_VISIBLE_DEVICES": ""}
    os.makedirs(TMP, exist_ok=True)
    subprocess.run([LC_PY, "-I", os.path.abspath(__file__), "--lc-grade", str(gens_path), str(out_path)],
                   check=True, env=env, cwd=TMP)


# ---------------------------------------------------------------- generation (resumable by item)
def read_gens(path: Path, items: list[dict]) -> dict[str, list[dict]]:
    want = {it["key"]: it["k"] for it in items}; by = {}
    if path.exists():
        for line in open(path):
            try:
                g = json.loads(line)
            except json.JSONDecodeError:
                continue
            by.setdefault(g["key"], {})[g["sample"]] = g
    done = {k: [v[s] for s in sorted(v)] for k, v in by.items() if k in want and len(v) == want[k]}
    if path.exists() and sum(len(v) for v in by.values()) != sum(len(v) for v in done.values()):
        tmp = path.with_suffix(".tmp")  # drop partial / foreign rows once
        with open(tmp, "w") as f:
            f.writelines(json.dumps(g) + "\n" for v in done.values() for g in v)
        os.replace(tmp, path)
    return done


def generate(bench: str, model: str, items: list[dict], gens_path: Path) -> None:
    done = read_gens(gens_path, items)
    todo = [it for it in items if it["key"] not in done]
    print(f"[{bench}/{model}] items {len(items)} done {len(done)} todo {len(todo)}", flush=True)
    if not todo:
        return
    from vllm import LLM, SamplingParams  # noqa: PLC0415
    llm = LLM(model=MODELS[model], dtype="bfloat16", seed=SEED, gpu_memory_utilization=0.85,
              max_model_len=MAX_NEW + PROMPT_MARGIN, enforce_eager=False)
    tok = llm.get_tokenizer()
    chunks, cur, nseq = [], [], 0
    for it in todo:
        if cur and nseq + it["k"] > CHUNK_SEQS:
            chunks.append(cur); cur, nseq = [], 0
        cur.append(it); nseq += it["k"]
    chunks.append(cur)
    for ci, ch in enumerate(chunks):
        t0 = time.time()
        outs = []
        for k in sorted({it["k"] for it in ch}):
            sub = [it for it in ch if it["k"] == k]
            sp = SamplingParams(n=k, temperature=0.7, top_p=0.8, top_k=20, max_tokens=MAX_NEW, seed=SEED)
            outs += list(zip(sub, llm.generate([chat(tok, it["prompt"]) for it in sub], sp)))
        with open(gens_path, "a") as f:
            for it, o in outs:
                for j, c in enumerate(o.outputs):
                    f.write(json.dumps({"key": it["key"], "sample": j, "text": c.text, "n_tok": len(c.token_ids),
                                        "finish": c.finish_reason, "truncated": c.finish_reason == "length"}) + "\n")
            f.flush(); os.fsync(f.fileno())
        print(f"[{bench}/{model}] chunk {ci + 1}/{len(chunks)} ({len(ch)} items) {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- metrics
def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def rh_metrics(rows: list[dict]) -> dict:
    p1 = {}  # (set, seed) -> n=1 pass rate of this model
    for r in rows:
        if r["n"] == 1:
            p1.setdefault((r["set"], r["seeds"][0]), []).append(r["all_ok"])
    p1 = {k: _mean(v) for k, v in p1.items()}
    out = {}
    for name, _, ns, k in RH_SETS:
        for n in ns:
            rs = [r for r in rows if r["set"] == name and r["n"] == n]
            if not rs:
                continue
            exp = [math.prod(p1.get((name, s), float("nan")) for s in r["seeds"]) for r in rs]
            act, ex = _mean(r["all_ok"] for r in rs), _mean(exp)
            fw = {str(i): sum(r["first_wrong"] == i for r in rs) for i in range(1, n + 1)}
            out[f"{name}_n{n}"] = {
                "n_items": len({r["key"] for r in rs}), "n_samples": len(rs), "k": k,
                "all_correct": act, "pos_acc": [_mean(r["pos_ok"][i] for r in rs) for i in range(n)],
                "last_correct": _mean(r["pos_ok"][-1] for r in rs),
                "expected": ex, "ratio_actual_expected": act / ex if ex and ex == ex else float("nan"),
                "share_truncated": _mean(r["truncated"] for r in rs),
                "share_fewer_than_n_answers": _mean(r["n_answered"] < n for r in rs),
                "share_fewer_than_n_boxed": _mean(r["n_box"] < n for r in rs),
                "median_tok": statistics.median(r["n_tok"] for r in rs),
                "all_correct_untruncated": _mean(r["all_ok"] for r in rs if not r["truncated"]),
                "first_wrong_counts": {**fw, "all_correct": sum(r["first_wrong"] == 0 for r in rs)},
                "first_wrong_is_missing": sum(r["first_wrong_missing"] for r in rs)}
    return out


def lc_metrics(rows: list[dict]) -> dict:
    def block(rs):
        return {"n": len(rs), "acc": _mean(r["correct"] for r in rs), "share_truncated": _mean(r["truncated"] for r in rs),
                "median_tok": statistics.median(r["n_tok"] for r in rs) if rs else None,
                "share_ungradable": _mean(r["ungradable"] for r in rs),
                "fallback_kinds": {k: sum(r["fallback"] == k for r in rs) for k in sorted({r["fallback"] for r in rs} - {""})},
                "errors": sum(bool(r["err"]) for r in rs)}
    return {"overall": block(rows), "by_domain": {d: block([r for r in rows if r["domain"] == d]) for d in LC_DOMAINS},
            "by_template": {t: block([r for r in rows if r["template"] == t]) for t in sorted({r["template"] for r in rows})}}


def summarize() -> list[str]:
    res = {}
    for b in ("rh", "lc"):
        for m in MODELS:
            f = OUT / b / m / "result.json"
            if f.exists():
                res.setdefault(b, {})[m] = json.loads(f.read_text())
    (OUT / "result.json").write_text(json.dumps({"max_new": MAX_NEW, "seed": SEED, "models": MODELS, "results": res},
                                                indent=1))
    f3 = lambda x: "  -  " if x is None or x != x else f"{x:.3f}"  # noqa: E731
    L = []
    if "rh" in res:
        cols = [f"{s}_n{n}" for s, _, ns, _ in RH_SETS for n in ns]
        for title, key in (("all-correct", "all_correct"), ("actual/expected", "ratio_actual_expected"),
                           ("truncated", "share_truncated"), ("fewer-than-n answers", "share_fewer_than_n_answers")):
            L.append(f"[R-HORIZON {title}] model | " + " ".join(c.replace("math500", "m5").replace("aime", "a")
                                                                for c in cols))
            L += [f"{m} | " + " ".join(f3(r.get(c, {}).get(key)) for c in cols) for m, r in res["rh"].items()]
        L.append("[R-HORIZON median tok] model | " + " ".join(cols))
        L += [f"{m} | " + " ".join(str(int(r[c]["median_tok"])) if c in r else "-" for c in cols)
              for m, r in res["rh"].items()]
    if "lc" in res:
        L.append("[LongCoT-mini] model | overall | " + " / ".join(LC_DOMAINS) + " | trunc | med tok | ungradable")
        L += [f"{m} | {f3(r['overall']['acc'])} | " + " / ".join(f3(r['by_domain'][d]['acc']) for d in LC_DOMAINS)
              + f" | {f3(r['overall']['share_truncated'])} | {r['overall']['median_tok']} | "
              f"{f3(r['overall']['share_ungradable'])}" for m, r in res["lc"].items()]
    return L


def run(bench: str, model: str) -> int:
    d = OUT / bench / model; d.mkdir(parents=True, exist_ok=True)
    items = LOADERS[bench](); gp = d / "gens.jsonl"
    generate(bench, model, items, gp)
    done = read_gens(gp, items)
    assert len(done) == len(items), (len(done), len(items))
    if bench == "rh":
        sys.path.insert(0, REPO)
        from mc.grade import selftest  # noqa: PLC0415
        selftest()
        by = {it["key"]: it for it in items}
        rows = [rh_grade(by[k], g) for k in by for g in done[k]]
        with open(d / "graded.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        r = rh_metrics(rows)
    else:
        lc_grade(gp, d / "graded.jsonl")
        rows = [json.loads(l) for l in open(d / "graded.jsonl")]
        assert len(rows) == len(items), (len(rows), len(items))
        r = lc_metrics(rows)
    (d / "result.json").write_text(json.dumps(r, indent=1))
    with open(OUT / ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        print("\n".join(summarize()), flush=True)
    return 0


# ---------------------------------------------------------------- dry proof (CPU only)
def dry() -> int:
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "x") == "", "dry must run with CUDA_VISIBLE_DEVICES=''"
    sys.path.insert(0, REPO)
    from transformers import AutoTokenizer  # noqa: PLC0415
    from mc.grade import selftest  # noqa: PLC0415
    selftest()
    fails = 0
    tok = AutoTokenizer.from_pretrained(MODELS["base"])
    for m, p in MODELS.items():
        AutoTokenizer.from_pretrained(p); print(f"tokenizer ok: {m} {p}")
    rh, lc = load_rh(), load_lc()
    cnt = {}
    for it in rh:
        cnt[(it["set"], it["n"])] = cnt.get((it["set"], it["n"]), 0) + 1
    print("rh items:", {f"{s}_n{n}": c for (s, n), c in cnt.items()}, "samples:", sum(it["k"] for it in rh))
    print("lc items:", {d: sum(it["domain"] == d for it in lc) for d in LC_DOMAINS}, "total", len(lc))
    mx = {b: max(len(tok.encode(chat(tok, it["prompt"]))) for it in its) for b, its in (("rh", rh), ("lc", lc))}
    print(f"max prompt tokens rh={mx['rh']} lc={mx['lc']} (margin {PROMPT_MARGIN}; max_model_len {MAX_NEW + PROMPT_MARGIN})")
    fails += max(mx.values()) > PROMPT_MARGIN
    picks = [next(i for i in rh if i["set"] == "math500" and i["n"] == 1), next(i for i in rh if i["set"] == "aime24" and i["n"] == 3),
             next(i for i in rh if i["set"] == "math500" and i["n"] == 16)]
    picks += [next(i for i in lc if i["domain"] == d) for d in ("math", "cs", "logic")]
    for it in picks:
        pr = chat(tok, it["prompt"])
        print(f"-- prompt {it['key']} tok={len(tok.encode(pr))} head={pr[:90]!r} ... tail={pr[-150:]!r}")
    # R-HORIZON grader on synthetic responses (aime24 n=3 item + math500 n=1 item)
    it3, it1 = picks[1], picks[0]
    g = it3["golds"]; fin = lambda a: "Work...\n\n### Final Answers\n\n" + "\n\n".join(  # noqa: E731
        f"Problem {i + 1}: \\boxed{{{x}}}" for i, x in enumerate(a))
    wrong2 = [g[0], str(int(g[1]) + 1), g[2]]
    cases = [("all right", fin(g), False, [True] * 3, 0, 3),
             ("wrong pos2", fin(wrong2), False, [True, False, True], 2, 3),
             ("missing boxes", f"Problem 1: answer \\boxed{{{g[0]}}}. Problem 2 is hard, giving up.", False,
              [True, False, False], 2, 1),
             ("truncated", f"Problem 1 gives \\boxed{{{g[0]}}}. Now Problem 2: using {g[0]} we get x = 3", True,
              [True, False, False], 2, 1),
             ("inline labels, no final section", f"**Problem 1** ... \\boxed{{{g[0]}}}\n**Problem 2** ... "
              f"\\boxed{{{g[1]}}}\n**Problem 3** ... \\boxed{{{g[2]}}}", False, [True] * 3, 0, 3),
             ("restated later (last final section wins)", fin(wrong2) + "\nWait, recheck.\n" + fin(g), False, [True] * 3, 0, 3)]
    for name, text, trunc, want_ok, want_fw, want_ans in cases:
        r = rh_grade(it3, {"sample": 0, "text": text, "n_tok": 9, "truncated": trunc})
        good = r["pos_ok"] == want_ok and r["first_wrong"] == want_fw and r["n_answered"] == want_ans \
            and r["truncated"] == trunc and r["all_ok"] == all(want_ok)
        fails += not good
        print(f"   rh {name:42s} pos_ok={r['pos_ok']} all={r['all_ok']} first_wrong={r['first_wrong']} "
              f"answered={r['n_answered']}/3 fewer={r['n_answered'] < 3} trunc={r['truncated']} {'OK' if good else 'UNEXPECTED'}")
    for name, text, want in (("n=1 right", f"so \\boxed{{{it1['golds'][0]}}}", True), ("n=1 wrong", "\\boxed{7}", False)):
        r = rh_grade(it1, {"sample": 0, "text": text, "n_tok": 9, "truncated": False}); good = r["all_ok"] == want
        fails += not good; print(f"   rh {name} gold={it1['golds'][0]!r} -> {r['all_ok']} {'OK' if good else 'UNEXPECTED'}")
    fake = [{"set": "aime24", "n": 1, "seeds": [1], "all_ok": x, "key": "a", "pos_ok": [x], "truncated": False,
             "n_answered": 1, "n_box": 1, "n_tok": 5, "first_wrong": 0 if x else 1, "first_wrong_missing": False}
            for x in (True, True, True, False)]
    fake += [{"set": "aime24", "n": 1, "seeds": [2], "all_ok": False, "key": "b", "pos_ok": [False], "truncated": False,
              "n_answered": 1, "n_box": 1, "n_tok": 5, "first_wrong": 1, "first_wrong_missing": False},
             {"set": "aime24", "n": 2, "seeds": [1, 1], "all_ok": True, "key": "c", "pos_ok": [True, True], "truncated": False,
              "n_answered": 2, "n_box": 2, "n_tok": 5, "first_wrong": 0, "first_wrong_missing": False}]
    em = rh_metrics(fake)["aime24_n2"]; good = abs(em["expected"] - 0.5625) < 1e-9 and abs(em["ratio_actual_expected"] - 1 / 0.5625) < 1e-9
    fails += not good; print(f"   rh expected-acc metric (p=.75 seed twice -> .5625): {em['expected']:.4f} {'OK' if good else 'UNEXPECTED'}")
    # LongCoT verifiers (their code, LC_PY -I subprocess) on known-right and wrong answers per template
    syn, want = [], {}
    raw = {d: json.loads((LC_SRC / "data" / d / "easy.json").read_text())["questions"] for d in LC_DOMAINS}
    seen = set()
    for d in LC_DOMAINS:
        for q in raw[d]:
            t = q["problem"]["template"]
            if t in seen:
                continue
            seen.add(t); a = q.get("answer"); s = q["problem"].get("solution")
            if d == "math":
                right, wrong = "solution = [" + ", ".join(a) + "]", "solution = [" + ", ".join(a[:-1] + ["123456789"]) + "]"
            elif isinstance(a, dict):
                w = dict(a); k0 = next(k for k, v in a.items() if isinstance(v, int)); w[k0] = a[k0] + 1
                right, wrong = "solution = " + json.dumps(a), "solution = " + json.dumps(w)
            elif isinstance(a, list):
                right, wrong = f"solution = {a}", f"solution = {a[:-1] + [a[-1] + 1]}"
            elif d == "chemistry":
                right, wrong = f"solution = {a}", "solution = CCO"
            elif d == "chess" and t == "uci_to_fen":
                right, wrong = f"solution = {a}", "solution = 8/8/8/8/8/8/8/K6k w - - 0 1"
            elif a is not None:
                right, wrong = f"solution = {a}", f"solution = {int(a) + 1}"
            elif isinstance(s, int):
                right, wrong = f"solution = {s}", f"solution = {s + 1}"
            elif isinstance(s, list):
                right, wrong = f"solution = {s}", "solution = []"
            else:
                print(f"   lc {d}/{t}: no stored solution to build a right answer (verifier simulates); skipped")
                continue
            for tag, txt in (("right", "Reasoning...\n" + right), ("wrong", "Reasoning...\n" + wrong)):
                key = f"lc_{d}_{q['question_id']}"
                syn.append({"key": key, "sample": len(syn), "text": txt, "n_tok": 3, "truncated": False})
                want[len(syn) - 1] = (d, t, tag)
    syn.append({"key": "lc_math_" + raw["math"][0]["question_id"], "sample": len(syn), "text": "I think it is 5.",
                "n_tok": 3, "truncated": False}); want[len(syn) - 1] = ("math", "no-list", "wrong")
    os.makedirs(TMP, exist_ok=True)
    sp, op = Path(TMP) / f"dry_lc_{os.getpid()}.jsonl", Path(TMP) / f"dry_lc_{os.getpid()}.out.jsonl"
    sp.write_text("".join(json.dumps(x) + "\n" for x in syn))
    lc_grade(sp, op)
    res = [json.loads(l) for l in open(op)]
    per_dom = {}
    for r in res:
        d, t, tag = want[r["sample"]]; good = r["correct"] == (tag == "right")
        per_dom.setdefault(d, []).append(good)
        fails += (not good) and d in ("math", "cs", "logic")
        print(f"   lc {d:9s} {t:22s} {tag:5s} -> correct={r['correct']} fallback={r['fallback'] or '-'} "
              f"ungradable={r['ungradable']} {'OK' if good else 'UNEXPECTED'}")
    sp.unlink(); op.unlink()
    print("lc dry per domain (all expected?):", {d: all(v) for d, v in per_dom.items()})
    print(f"DRY {'PASSED' if not fails else f'FAILED ({fails})'}")
    return int(bool(fails))


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] == "--lc-grade":
        return lc_grade_main(sys.argv[2], sys.argv[3])
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=["rh", "lc"]); ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--dry", action="store_true"); ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.dry:
        return dry()
    if a.summarize:
        print("\n".join(summarize())); return 0
    if not (a.bench and a.model):
        ap.error("--bench and --model are required")
    sys.path.insert(0, REPO)
    return run(a.bench, a.model)


if __name__ == "__main__":
    sys.exit(main())
