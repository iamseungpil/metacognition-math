#!/usr/bin/env python
r"""a262 (12-10) code transfer probe, eval-only. Does the math re-check habit (RLBT / RLRT) carry over to coding?

Bench: LiveCodeBench code_generation_lite test6.jsonl (= the release_v6 delta, 175 problems, contests 2025-01..2025-04;
stdin/stdout AtCoder + functional LeetCode, public + hidden tests). Local copy /hdd_data/seungpil/scratch/data/lcb/.
Gen: vLLM, plain chat prompt (no system), k=8, T=0.7 top-p 0.8 top-k 20, max_new 16,384, seed 11 (same for all models).
Score: LAST ```python block (and FIRST block) run on all tests in a sandbox subprocess per test
(RLIMIT_CPU 10 s, RLIMIT_AS 2 GB, wall 15 s + killpg, unshare -rn + socket block, cwd under /hdd_data/seungpil/tmp/codeprobe),
stop at first failing test, <= 8 runner processes.
usage: a262_code_probe.py --model base|rlbt|rlrt [--limit N] | --dry | --summarize
"""
from __future__ import annotations

import argparse
import base64
import fcntl
import hashlib
import io
import json
import math
import os
import pickle
import re
import resource
import shutil
import signal
import statistics
import subprocess
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODELS = {"base": "/hdd_data/seungpil/scratch/models/Qwen3-4B-Instruct-2507",
          "rlbt": "/hdd_data/seungpil/scratch/models/merged_TdecayB0r_s3_step20_step20",
          "rlrt": "/hdd_data/seungpil/scratch/models/merged_pub_r20kw_rlrt_s3_step60_step60"}
BENCH = Path("/hdd_data/seungpil/scratch/data/lcb/test6.jsonl")
OUT = Path("/hdd_data/seungpil/scratch/analysis/code_probe_1210")
TMP = Path("/hdd_data/seungpil/tmp/codeprobe")
K, MAX_NEW, SEED = 8, 16384, 11
CPU_S, WALL_S, MEM_B, FSIZE_B, NPAR = 10, 15, 2 * 1024 ** 3, 256 * 1024 ** 2, 8
SUFFIX = "Write a Python solution. Put the final code in one ```python block."
FUNC_PRELUDE = ("from typing import *\nfrom collections import *\nfrom functools import *\nfrom itertools import *\n"
                "from heapq import *\nfrom bisect import *\nimport math, string, re, sys\nsys.setrecursionlimit(10**6)\n")
BLOCK_RE = re.compile(r"```(?:python3?|py)[ \t]*\n(.*?)```", re.S | re.I)
RECHECK_RE = re.compile(r"\bwait\b|double[- ]check|let me verify|let me test|trace through", re.I)
TRACE_RE = re.compile(r"(?:trac(?:e|ing)|simulat(?:e|ing)|walk(?:ing)? through|run(?:ning)? through|dry[- ]run|test(?:ing)?|"
                      r"check(?:ing)?|verify(?:ing)?)\b[^.\n]{0,40}?\b(?:with|on|against|using|for)\s+(?:the\s+)?"
                      r"(?:first\s+|second\s+|third\s+|given\s+)?(?:example|sample|input|test case)|"
                      r"trac(?:e|ing) through|dry[- ]run", re.I)


# ---------------------------------------------------------------- sandbox child (runs generated code)
def child(mode: str, d: str) -> None:
    """Child process: already under rlimits / new session / (net namespace). Never imports anything heavy."""
    import socket as _s
    def _blocked(*a, **k):
        raise OSError("network disabled in code probe")
    for n in ("socket", "create_connection", "socketpair", "fromfd", "getaddrinfo"):
        setattr(_s, n, _blocked)
    dp = Path(d); code = (dp / "prog.py").read_text()
    if mode == "stdin":
        sys.argv = ["prog.py"]
        exec(compile(code, "prog.py", "exec"), {"__name__": "__main__", "__builtins__": __builtins__})
        sys.stdout.flush(); return
    func = (dp / "func.txt").read_text().strip()
    args = [json.loads(x) for x in (dp / "args.txt").read_text().split("\n") if x.strip()]
    ns = {"__name__": "solution", "__builtins__": __builtins__}
    exec(compile(FUNC_PRELUDE + code, "prog.py", "exec"), ns)
    res = getattr(ns["Solution"](), func)(*args)
    (dp / "result.json").write_text(json.dumps(res))


def _limits() -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_S, CPU_S + 1))
    resource.setrlimit(resource.RLIMIT_AS, (MEM_B, MEM_B))
    resource.setrlimit(resource.RLIMIT_FSIZE, (FSIZE_B, FSIZE_B))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _have_unshare() -> bool:
    try:
        return subprocess.run(["unshare", "-rn", "true"], capture_output=True, timeout=10).returncode == 0
    except Exception:
        return False


UNSHARE = None


def run_one(mode: str, code: str, wd: Path, inp_path: Path | None = None, func: str = "", args_text: str = ""):
    """One test, one sandboxed process. Returns (status, stdout_or_result_text). status: ok|rte|timeout."""
    global UNSHARE
    if UNSHARE is None:
        UNSHARE = _have_unshare()
    wd.mkdir(parents=True, exist_ok=True)
    (wd / "prog.py").write_text(code)
    for f in ("result.json", "out.txt"):
        (wd / f).unlink(missing_ok=True)
    if mode == "func":
        (wd / "func.txt").write_text(func); (wd / "args.txt").write_text(args_text)
    cmd = (["unshare", "-rn"] if UNSHARE else []) + [sys.executable, "-I", os.path.abspath(__file__),
                                                     "--child", mode, str(wd)]
    env = {"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0", "HOME": str(wd), "TMPDIR": str(wd), "LANG": "C.UTF-8"}
    fin = open(inp_path, "rb") if inp_path else subprocess.DEVNULL
    with open(wd / "out.txt", "wb") as fout:
        p = subprocess.Popen(cmd, stdin=fin, stdout=fout, stderr=subprocess.DEVNULL, cwd=wd, env=env,
                             preexec_fn=_limits, start_new_session=True)
        try:
            rc = p.wait(timeout=WALL_S)
        except subprocess.TimeoutExpired:
            rc = None
        finally:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
    if inp_path:
        fin.close()
    if rc is None or rc in (-signal.SIGXCPU, -signal.SIGKILL):
        return "timeout", ""
    if rc != 0:
        return "rte", ""
    if mode == "func":
        r = wd / "result.json"
        return ("ok", r.read_text()) if r.exists() else ("rte", "")
    return "ok", (wd / "out.txt").read_text(errors="replace")


def _num_eq(a: str, b: str) -> bool:
    try:
        x, y = float(a), float(b)
    except ValueError:
        return False
    return math.isclose(x, y, rel_tol=1e-6, abs_tol=1e-6)


def stdout_eq(got: str, exp: str) -> bool:
    g = [l.strip() for l in got.strip().split("\n")]; e = [l.strip() for l in exp.strip().split("\n")]
    if g == e:
        return True
    if len(g) != len(e):
        return False
    for gl, el in zip(g, e):
        gt, et = gl.split(), el.split()
        if gt == et:
            continue
        if len(gt) != len(et) or not all(a == b or _num_eq(a, b) for a, b in zip(gt, et)):
            return False
    return True


def func_eq(got: str, exp: str) -> bool:
    try:
        g, e = json.loads(got), json.loads(exp)
    except Exception:
        return False
    if g == e:
        return True
    if isinstance(g, (int, float)) and isinstance(e, (int, float)) and not isinstance(g, bool):
        return math.isclose(g, e, rel_tol=1e-6, abs_tol=1e-6)
    return False


def run_tests(prob: dict, code: str, wd: Path) -> dict:
    """All tests (public then hidden), stop at first failure."""
    n = len(prob["tests"])
    for i, t in enumerate(prob["tests"]):
        if prob["mode"] == "stdin":
            st, out = run_one("stdin", code, wd, inp_path=Path(t["in_path"]))
            ok = st == "ok" and stdout_eq(out, t["output"])
        else:
            st, out = run_one("func", code, wd, func=prob["func"], args_text=t["input"])
            ok = st == "ok" and func_eq(out, t["output"])
        if not ok:
            return {"pass": False, "n_pass": i, "n_tests": n, "fail": st if st != "ok" else "wrong"}
    return {"pass": True, "n_pass": n, "n_tests": n, "fail": ""}


# ---------------------------------------------------------------- bench
class _StrOnly(pickle.Unpickler):
    def find_class(self, module, name):  # private tests are a pickled str; refuse any object
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def load_bench(limit: int, run_dir: Path) -> list[dict]:
    probs = []
    for line in open(BENCH):
        r = json.loads(line)
        priv = _StrOnly(io.BytesIO(zlib.decompress(base64.b64decode(r["private_test_cases"])))).load()
        tests = json.loads(r["public_test_cases"]) + json.loads(priv)
        mode = "stdin" if tests[0]["testtype"] == "stdin" else "func"
        meta = json.loads(r["metadata"] or "{}")
        probs.append({"qid": r["question_id"], "title": r["question_title"], "content": r["question_content"],
                      "difficulty": r["difficulty"], "platform": r["platform"], "starter": r["starter_code"],
                      "mode": mode, "func": meta.get("func_name", ""), "tests": tests})
    probs.sort(key=lambda p: p["qid"])
    if limit:
        probs = probs[:limit]
    for p in probs:  # stdin inputs as files once (runner reads them read-only)
        if p["mode"] == "stdin":
            d = run_dir / "inputs" / p["qid"]; d.mkdir(parents=True, exist_ok=True)
            for i, t in enumerate(p["tests"]):
                f = d / f"{i}.in"; f.write_text(t["input"]); t["in_path"] = str(f)
    return probs


def prompt_text(p: dict) -> str:
    body = p["content"].strip()
    if p["mode"] == "func":
        body += "\n\nStarter code:\n```python\n" + p["starter"].rstrip() + "\n```"
    else:
        body += "\n\nThe program reads from standard input and writes to standard output."
    return body + "\n\n" + SUFFIX


def blocks(text: str) -> list[str]:
    return [b.strip() for b in BLOCK_RE.findall(text)]


# ---------------------------------------------------------------- generation + scoring
def generate(model: str, probs: list[dict], tok) -> list[dict]:
    from vllm import LLM, SamplingParams  # noqa: PLC0415
    prompts = [tok.apply_chat_template([{"role": "user", "content": prompt_text(p)}], tokenize=False,
                                       add_generation_prompt=True) for p in probs]
    llm = LLM(model=MODELS[model], dtype="bfloat16", seed=SEED, gpu_memory_utilization=0.85,
              max_model_len=MAX_NEW + 4096, enforce_eager=False)
    outs = llm.generate(prompts, SamplingParams(n=K, temperature=0.7, top_p=0.8, top_k=20, max_tokens=MAX_NEW,
                                                seed=SEED))
    rows = []
    for p, o in zip(probs, outs):
        for j, c in enumerate(o.outputs):
            rows.append({"qid": p["qid"], "sample": j, "text": c.text, "n_tok": len(c.token_ids),
                         "truncated": c.finish_reason == "length"})
    return rows


def score(model: str, probs: list[dict], gens: list[dict], tok, run_dir: Path) -> list[dict]:
    by = {p["qid"]: p for p in probs}
    jobs = {}  # (qid, code_hash) -> code ; dedupe identical programs per problem
    for g in gens:
        bl = blocks(g["text"]); g["blocks"] = bl
        for c in {bl[0], bl[-1]} if bl else ():
            jobs[(g["qid"], hashlib.sha1(c.encode()).hexdigest())] = c
    t0 = time.time(); res = {}

    def _w(item):
        (qid, h), code = item
        wd = run_dir / "work" / f"{qid}_{h[:12]}"
        try:
            return (qid, h), run_tests(by[qid], code, wd)
        finally:
            shutil.rmtree(wd, ignore_errors=True)
    with ThreadPoolExecutor(NPAR) as ex:
        for i, (k_, v) in enumerate(ex.map(_w, jobs.items()), 1):
            res[k_] = v
            if i % 500 == 0:
                print(f"[{model}] scored {i}/{len(jobs)} programs {time.time() - t0:.0f}s", flush=True)
    rows = []
    for g in gens:
        bl, text, p = g["blocks"], g["text"], by[g["qid"]]
        none = {"pass": False, "n_pass": 0, "n_tests": len(p["tests"]), "fail": "no_block"}
        first = res[(g["qid"], hashlib.sha1(bl[0].encode()).hexdigest())] if bl else none
        last = res[(g["qid"], hashlib.sha1(bl[-1].encode()).hexdigest())] if bl else none
        i_last = text.rfind("```python") if bl else len(text)
        m = BLOCK_RE.search(text)
        pre_first = text[:m.start()] if m else text
        rows.append({"model": model, "qid": g["qid"], "sample": g["sample"], "difficulty": p["difficulty"],
                     "platform": p["platform"], "n_tok": g["n_tok"], "truncated": g["truncated"],
                     "tok_before_first_block": len(tok.encode(pre_first, add_special_tokens=False)),
                     "n_blocks": len(bl), "revised": bool(bl) and bl[0] != bl[-1],
                     "first_pass": first["pass"], "last_pass": last["pass"], "last_fail": last["fail"],
                     "last_n_pass": last["n_pass"], "n_tests": last["n_tests"],
                     "n_recheck": len(RECHECK_RE.findall(text)),
                     "hand_trace": bool(TRACE_RE.search(text[:i_last]))})
    return rows


def metrics(rows: list[dict]) -> dict:
    n = len(rows); mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")  # noqa: E731
    probs = {}
    for r in rows:
        probs.setdefault(r["qid"], []).append(r)
    def p8(rs):
        return mean([any(x["last_pass"] for x in v) for v in rs.values()])
    rev = [r for r in rows if r["revised"]]
    out = {"n_samples": n, "n_problems": len(probs),
           "pass@1": mean([r["last_pass"] for r in rows]), "pass@8": p8(probs),
           "pass@1_first_block": mean([r["first_pass"] for r in rows]),
           "by_difficulty": {}, "median_tok": statistics.median(r["n_tok"] for r in rows),
           "median_tok_before_first_block": statistics.median(r["tok_before_first_block"] for r in rows),
           "mean_blocks": mean([r["n_blocks"] for r in rows]),
           "share_no_block": mean([r["n_blocks"] == 0 for r in rows]),
           "share_revised": mean([r["revised"] for r in rows]),
           "revised_first_wrong_last_right": sum(not r["first_pass"] and r["last_pass"] for r in rev),
           "revised_first_right_last_wrong": sum(r["first_pass"] and not r["last_pass"] for r in rev),
           "revised_n": len(rev),
           "rate_wrong_to_right_all": mean([not r["first_pass"] and r["last_pass"] for r in rows]),
           "rate_right_to_wrong_all": mean([r["first_pass"] and not r["last_pass"] for r in rows]),
           "recheck_per_1k_tok": 1000 * sum(r["n_recheck"] for r in rows) / max(1, sum(r["n_tok"] for r in rows)),
           "share_hand_trace": mean([r["hand_trace"] for r in rows]),
           "share_truncated": mean([r["truncated"] for r in rows]),
           "pass@1_untruncated": mean([r["last_pass"] for r in rows if not r["truncated"]]),
           "fail_kinds": {k: sum(r["last_fail"] == k for r in rows) for k in ("wrong", "rte", "timeout", "no_block")}}
    for d in ("easy", "medium", "hard"):
        rs = [r for r in rows if r["difficulty"] == d]
        sub = {q: v for q, v in probs.items() if v[0]["difficulty"] == d}
        out["by_difficulty"][d] = {"n_problems": len(sub), "pass@1": mean([r["last_pass"] for r in rs]),
                                   "pass@8": p8(sub)}
    return out


def summarize() -> list[str]:
    res = {m: json.loads((OUT / f"result_{m}.json").read_text()) for m in MODELS if (OUT / f"result_{m}.json").exists()}
    (OUT / "result.json").write_text(json.dumps({"bench": "LiveCodeBench code_generation_lite test6 (release_v6 delta)",
                                                 "k": K, "max_new": MAX_NEW, "models": MODELS, "results": res}, indent=1))
    with open(OUT / "per_sample.jsonl", "w") as f:
        for m in res:
            f.write((OUT / f"per_sample_{m}.jsonl").read_text())
    f3 = lambda x: f"{x:.3f}"  # noqa: E731
    L = ["[LCB v6 delta k=8 16k] model | pass@1 | pass@8 | p@1 easy/med/hard | p@1 untrunc",
         *[f"{m} | {f3(r['pass@1'])} | {f3(r['pass@8'])} | " + "/".join(f3(r['by_difficulty'][d]['pass@1'])
           for d in ("easy", "medium", "hard")) + f" | {f3(r['pass@1_untruncated'])}" for m, r in res.items()],
         "model | med tok | med tok pre-code | blocks/resp | revised | trunc",
         *[f"{m} | {r['median_tok']:.0f} | {r['median_tok_before_first_block']:.0f} | {r['mean_blocks']:.2f} | "
           f"{f3(r['share_revised'])} | {f3(r['share_truncated'])}" for m, r in res.items()],
         "model | first-block p@1 | wrong->right | right->wrong (of revised n) | recheck/1k | hand-trace",
         *[f"{m} | {f3(r['pass@1_first_block'])} | {r['revised_first_wrong_last_right']} | "
           f"{r['revised_first_right_last_wrong']} (n={r['revised_n']}) | {r['recheck_per_1k_tok']:.2f} | "
           f"{f3(r['share_hand_trace'])}" for m, r in res.items()]]
    return L


# ---------------------------------------------------------------- dry proof (no GPU)
def dry() -> int:
    from transformers import AutoTokenizer  # noqa: PLC0415
    run_dir = TMP / f"dry_{os.getpid()}"
    probs = load_bench(0, run_dir)
    pick = [p for p in probs if p["mode"] == "stdin"][:3] + [p for p in probs if p["mode"] == "func"][:2]
    tok = AutoTokenizer.from_pretrained(MODELS["base"])
    fails = 0
    print(f"unshare -rn available: {_have_unshare()}; problems: {len(probs)}; dry on {[p['qid'] for p in pick]}")
    for p in pick:
        pr = tok.apply_chat_template([{"role": "user", "content": prompt_text(p)}], tokenize=False,
                                     add_generation_prompt=True)
        print(f"-- {p['qid']} {p['mode']} {p['difficulty']} tests={len(p['tests'])} prompt_tok={len(tok.encode(pr))} "
              f"tail={pr[-120:]!r}")
        if p["mode"] == "stdin":
            table = {hashlib.sha256(t["input"].strip().encode()).hexdigest(): t["output"] for t in p["tests"]}
            oracle = ("import sys,hashlib\nT=" + repr(table) + "\nprint(T[hashlib.sha256(sys.stdin.read().strip()"
                      ".encode()).hexdigest()],end='')\n")
            wrong = "import sys\nsys.stdin.read()\nprint(-12345)\n"
        else:
            table = {hashlib.sha256(json.dumps([json.loads(x) for x in t["input"].split("\n") if x.strip()]).encode())
                     .hexdigest(): t["output"] for t in p["tests"]}
            oracle = ("import json,hashlib\nT=" + repr(table) + "\nclass Solution: pass\ndef _f(self,*a): return "
                      "json.loads(T[hashlib.sha256(json.dumps(list(a)).encode()).hexdigest()])\nsetattr(Solution,"
                      + repr(p["func"]) + ",_f)\n")
            wrong = f"class Solution:\n    def {p['func']}(self, *a):\n        return -12345\n"
        for name, code, want in (("oracle", oracle, True), ("wrong", wrong, False)):
            t0 = time.time(); r = run_tests(p, code, run_dir / "work" / name)
            good = r["pass"] == want; fails += not good
            print(f"   {name:6s} pass={r['pass']} ({r['n_pass']}/{r['n_tests']} {r['fail']}) {time.time() - t0:.1f}s "
                  f"{'OK' if good else 'UNEXPECTED'}")
    wd = run_dir / "work" / "sandbox"; inp = run_dir / "empty.in"; inp.write_text("")
    checks = [("loop", "while True: pass\n", "timeout"), ("sleep", "import time\ntime.sleep(60)\n", "timeout"),
              ("membomb", "x = bytearray(3 * 1024**3)\nprint('ALLOC')\n", "rte"),
              ("net", "import socket\ntry:\n s=socket.create_connection(('1.1.1.1',53),timeout=3);print('NET_OPEN')\n"
                      "except Exception:\n print('NET_BLOCKED')\n", "NET_BLOCKED"),
              ("net_raw", "import _socket\ntry:\n s=_socket.socket();s.settimeout(3);s.connect(('1.1.1.1',53));"
                          "print('NET_OPEN')\nexcept Exception:\n print('NET_BLOCKED')\n", "NET_BLOCKED")]
    for name, code, want in checks:
        t0 = time.time(); st, out = run_one("stdin", code, wd, inp_path=inp)
        got = out.strip() if st == "ok" else st; good = got == want; fails += not good
        print(f"   sandbox {name:8s} -> {got} ({time.time() - t0:.1f}s) {'OK' if good else 'UNEXPECTED'}")
    txt = ("Plan.\n```python\nprint(1)\n```\nWait, let me test with the first example. Wait.\n```python\nprint(2)\n```\n"
           "Unclosed ```python\nprint(3)")
    bl = blocks(txt); good = bl == ["print(1)", "print(2)"] and len(RECHECK_RE.findall(txt)) == 3 \
        and bool(TRACE_RE.search(txt)); fails += not good
    print(f"   extract blocks={bl} recheck={len(RECHECK_RE.findall(txt))} trace={bool(TRACE_RE.search(txt))} "
          f"{'OK' if good else 'UNEXPECTED'}")
    shutil.rmtree(run_dir, ignore_errors=True)
    print(f"DRY {'PASSED' if not fails else f'FAILED ({fails})'}")
    return int(bool(fails))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS)); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry", action="store_true"); ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.dry:
        return dry()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.summarize:
        print("\n".join(summarize())); return 0
    from transformers import AutoTokenizer  # noqa: PLC0415
    m = a.model; run_dir = TMP / f"{m}_{os.getpid()}"
    probs = load_bench(a.limit, run_dir); tok = AutoTokenizer.from_pretrained(MODELS[m])
    gf = OUT / f"gens_{m}.jsonl"
    if gf.exists() and sum(1 for _ in open(gf)) == K * len(probs):
        gens = [json.loads(l) for l in open(gf)]; print(f"[{m}] reuse {gf}")
    else:
        t0 = time.time(); gens = generate(m, probs, tok)
        with open(gf, "w") as f:
            f.writelines(json.dumps(g) + "\n" for g in gens)
        print(f"[{m}] generated {len(gens)} in {time.time() - t0:.0f}s", flush=True)
    rows = score(m, probs, gens, tok, run_dir)
    shutil.rmtree(run_dir, ignore_errors=True)
    with open(OUT / f"per_sample_{m}.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    r = metrics(rows); (OUT / f"result_{m}.json").write_text(json.dumps(r, indent=1))
    print(f"[{m}] pass@1 {r['pass@1']:.3f} pass@8 {r['pass@8']:.3f} trunc {r['share_truncated']:.3f}", flush=True)
    with open(OUT / ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        done = [x for x in MODELS if (OUT / f"result_{x}.json").exists()]
        L = summarize()
        if len(done) == len(MODELS):
            print("\n".join(L), flush=True)
        else:
            print(f"[{m}] done; models finished so far: {done} (summary prints when all three are done)", flush=True)
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3]); sys.exit(0)
    sys.exit(main())
