#!/usr/bin/env python
r"""Code-track scorer (12-10, docs/CODE_TRACK_DESIGN.md) — plugged into mc/train_hook.pfx_rewards by
`MC_SCORER=scripts.code.code_scorer:code` (unset = the math path). gold/label = pool pid; tests = code_pool/tests/<pid>.json.gz.
Program of a row = LAST closed ```python block of prefix + continuation (unclosed blocks are invisible, so a cut row keeps
the last closed one); first attempt = last closed block of the prefix (the prefix is cut at the end of its first block).
`batch(pre, texts, refs)` grades every distinct (pid, program) of a step at once in <= 12 sandbox runners (a262 `run_one`:
rlimits, unshare -rn, killpg): rows without a new block reuse the first-block result, identical programs are graded once,
a program stops at its first failing test, tests are capped at 40 per problem, a program stops after PROG_S seconds and the
batch after BATCH_S seconds (overrun = fail, logged). `score()` returns the mc.probe.score keys; `first_ok()` = row class.
usage: code_scorer.py --selftest
"""
from __future__ import annotations

import atexit
import collections
import concurrent.futures as cf
import gzip
import hashlib
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts" / "launch")]
import a262_code_probe as P  # noqa: E402  (sandbox runner; its --child entry runs the generated code)
from mc.probe import CAT_CHARS, META_CATS, META_CHARS, META_RE  # noqa: E402

POOL = Path(os.environ.get("CODE_POOL") or "/hdd_data/seungpil/scratch/data/code_pool")
TMP = Path(os.environ.get("CODE_TMP") or "/hdd_data/seungpil/tmp/codescorer")
NRUN, TEST_CAP, MAX_PROBS = min(12, int(os.environ.get("CODE_RUNNERS") or 12)), 40, 256
PROG_S, BATCH_S = float(os.environ.get("CODE_PROG_S") or 60), float(os.environ.get("CODE_BATCH_S") or 300)


def blocks(text: str) -> list[tuple[int, int, str]]:
    """Closed python blocks (start, end, stripped code) — a262 BLOCK_RE."""
    return [(m.start(), m.end(), m.group(1).strip()) for m in P.BLOCK_RE.finditer(text)]


def _h(code: str) -> str:
    return hashlib.sha1(code.encode()).hexdigest()


class CodeScorer:
    def __init__(self, pool: Path = POOL, nrun: int = NRUN, cap: int = TEST_CAP, prog_s: float = PROG_S, batch_s: float = BATCH_S):
        self.pool, self.nrun, self.cap, self.prog_s, self.batch_s = Path(pool), nrun, cap, prog_s, batch_s
        self.res: dict = {}                       # (pid, sha1) -> {"pass", "n_pass", "n_tests", "fail"}
        self.over: set = set()                    # keys cut by the batch budget in the last batch (fail for that step)
        self.probs: collections.OrderedDict = collections.OrderedDict()
        self.ex, self.lock, self.dir = None, threading.Lock(), TMP / f"p{os.getpid()}"
        self.log: list = []                       # one dict per batch (selftest / caller)
        atexit.register(shutil.rmtree, self.dir, True)

    # ---- tests (cache by pid, capped, stdin inputs as files)
    def _prob(self, pid: str) -> dict:
        with self.lock:
            if pid in self.probs:
                self.probs.move_to_end(pid)
                return self.probs[pid]
        meta = self._meta().get(pid)
        if meta is None:
            raise KeyError(f"[code_scorer] pid {pid!r} not in {self.pool}/pool.jsonl")
        with gzip.open(self.pool / "tests" / f"{pid}.json.gz", "rt") as f:
            tests = json.load(f)[:self.cap]
        if meta["mode"] == "stdin":
            d = self.dir / "inputs" / pid
            d.mkdir(parents=True, exist_ok=True)
            for i, t in enumerate(tests):
                (d / f"{i}.in").write_text(t.pop("input")); t["in_path"] = str(d / f"{i}.in")   # noqa: E702
        p = {"pid": pid, "mode": meta["mode"], "func": meta.get("func", ""), "tests": tests}
        with self.lock:
            self.probs[pid] = p
        return p

    def _meta(self) -> dict:
        if not hasattr(self, "_m"):
            self._m = {m["pid"]: m for m in (json.loads(x) for x in open(self.pool / "pool.jsonl") if x.strip())}
        return self._m

    def _evict(self, keep: set) -> None:
        while len(self.probs) > MAX_PROBS and (old := next((k for k in self.probs if k not in keep), None)):
            self.probs.pop(old); shutil.rmtree(self.dir / "inputs" / old, ignore_errors=True)   # noqa: E702

    # ---- one program on one problem (a262 run_tests + per-program wall budget)
    def _run(self, pid: str, code: str) -> dict:
        p, key = self._prob(pid), (pid, _h(code))
        wd, t0, n = self.dir / "work" / f"{pid}_{key[1][:12]}_{threading.get_ident()}", time.time(), len(p["tests"])
        out = {"pass": True, "n_pass": n, "n_tests": n, "fail": ""}
        try:
            for i, t in enumerate(p["tests"]):
                if time.time() - t0 > self.prog_s:
                    out = {"pass": False, "n_pass": i, "n_tests": n, "fail": "budget"}
                    print(f"[code_scorer] program budget {self.prog_s:.0f}s overrun: {pid} {key[1][:12]} after {i}/{n} tests", flush=True)
                    break
                if p["mode"] == "stdin":
                    st, o = P.run_one("stdin", code, wd, inp_path=Path(t["in_path"]))
                    ok = st == "ok" and P.stdout_eq(o, t["output"])
                else:
                    st, o = P.run_one("func", code, wd, func=p["func"], args_text=t["input"])
                    ok = st == "ok" and P.func_eq(o, t["output"])
                if not ok:
                    out = {"pass": False, "n_pass": i, "n_tests": n, "fail": st if st != "ok" else "wrong"}
                    break
        finally:
            shutil.rmtree(wd, ignore_errors=True)
        self.res[key] = out
        return out

    def passed(self, pid: str, code: str) -> bool:
        key = (pid, _h(code))
        if key not in self.res and key in self.over:
            return False                               # cut by this step's batch budget (logged in batch)
        return bool((self.res.get(key) or self._run(pid, code))["pass"])

    # ---- the hook interface
    def batch(self, prefixes, conts, refs) -> dict:
        """Grade every distinct (pid, program) of the step — first attempt and final program of each row — in parallel."""
        t0, need = time.time(), {}
        for pre, cont, ref in zip(prefixes, conts, refs):
            pb, fb = blocks(str(pre)), blocks(str(pre) + str(cont))
            for c in {pb[-1][2] if pb else None, fb[-1][2] if fb else None} - {None}:
                if (str(ref), _h(c)) not in self.res:
                    need[(str(ref), _h(c))] = c
        pids = {k[0] for k in need}
        for pid in pids:
            self._prob(pid)
        self._evict(pids)
        self.over = set()
        if need:
            self.ex = self.ex or cf.ThreadPoolExecutor(self.nrun)
            futs = {self.ex.submit(self._run, k[0], c): k for k, c in need.items()}
            done, late = cf.wait(futs, timeout=self.batch_s)
            for f in late:
                f.cancel(); self.over.add(futs[f])     # noqa: E702 — a running one finishes in the background (<= PROG_S + 15 s)
            for f in done:
                f.result()                             # re-raise runner errors (a broken sandbox must stop the step, not read as fail)
        st = {"rows": len(refs), "programs": len(need), "pass": sum(bool(self.res.get(k, {}).get("pass")) for k in need),
              "overrun": len(self.over), "seconds": round(time.time() - t0, 2)}
        self.log.append(st)
        print(f"[code_scorer] batch {st}" + (f" OVERRUN (fail): {sorted(self.over)[:8]}" if self.over else ""), flush=True)
        return st

    def first_ok(self, prefix: str, ref) -> bool:
        """Row class: the prefix's last closed block (= its first attempt) passes all (capped) tests."""
        pb = blocks(str(prefix))
        return bool(pb) and self.passed(str(ref), pb[-1][2])

    def score(self, prefix: str, cont: str, ref) -> dict:
        """mc.probe.score keys for code: reopen = the continuation closed a new block · revised = last block != first block ·
        final_correct = last closed block of prefix+continuation passes · broke = not final_correct · meta/format/m_* = the
        same regexes on the continuation · committed = the prefix holds a block."""
        prefix, cont = str(prefix), str(cont)
        fb = blocks(prefix + cont)
        z, ok = any(s >= len(prefix) for s, _, _ in fb), bool(fb) and self.passed(str(ref), fb[-1][2])
        meta = bool(META_RE.search(cont[:META_CHARS]))
        return {"reopen": z, "revised": bool(fb) and fb[0][2] != fb[-1][2], "final_correct": ok, "broke": not ok,
                "meta": meta, "format": z and not meta, **{f"m_{k}": bool(r.search(cont[:CAT_CHARS])) for k, r in META_CATS.items()},
                "committed": bool(blocks(prefix))}


code = CodeScorer()   # MC_SCORER=scripts.code.code_scorer:code (lineage tag _code)


# ---------------------------------------------------------------- selftest (CPU; runs oracle/wrong programs in the sandbox)
def _oracle(p: dict) -> tuple[str, str]:
    """(right, wrong) programs for a problem — right = table of expected outputs keyed by the input (a263 dry)."""
    if p["mode"] == "stdin":
        table = {hashlib.sha256(Path(t["in_path"]).read_text().strip().encode()).hexdigest(): t["output"] for t in p["tests"]}
        return ("import sys,hashlib\nT=" + repr(table) + "\nprint(T[hashlib.sha256(sys.stdin.read().strip().encode()).hexdigest()],end='')",
                "import sys\nsys.stdin.read()\nprint(-12345)")
    table = {hashlib.sha256(json.dumps([json.loads(x) for x in t["input"].split("\n") if x.strip()]).encode()).hexdigest(): t["output"]
             for t in p["tests"]}
    return ("import json,hashlib\nT=" + repr(table) + "\nclass Solution: pass\ndef _f(self,*a): return json.loads(T[hashlib.sha256("
            "json.dumps(list(a)).encode()).hexdigest()])\nsetattr(Solution," + repr(p["func"]) + ",_f)",
            f"class Solution:\n    def {p['func']}(self, *a):\n        return -12345")


def _small(meta: dict, src: str, mode: str, n=1, lo=5, hi=40) -> list[str]:
    ms = [m for m in meta.values() if m["source"] == src and m["mode"] == mode and lo <= m["n_tests"] <= hi]
    return [m["pid"] for m in sorted(ms, key=lambda m: (POOL / "tests" / f"{m['pid']}.json.gz").stat().st_size)[:n]]


def selftest() -> int:
    sc, fails = CodeScorer(), 0
    meta = sc._meta()
    pick = _small(meta, "lcb", "stdin") + _small(meta, "lcb", "func") + _small(meta, "code_contests", "stdin")
    blk = lambda c: f"```python\n{c}\n```"   # noqa: E731
    keys = set(json.loads(json.dumps(__import__("mc.probe", fromlist=["score"]).score("\\boxed{1}", "Wait \\boxed{2}", "2"))))
    for pid in pick:
        right, wrong = _oracle(sc._prob(pid))
        cases = [("correct", "Plan.\n" + blk(right) + "\n", "This solution reads the input and prints the answer.", True, (False, False, True)),
                 ("wrong", "Plan.\n" + blk(wrong) + "\n", "This solution is correct.", False, (False, False, False)),
                 ("revised", "Plan.\n" + blk(wrong) + "\n", "Wait, let me test with the first example. It fails.\n" + blk(right) + "\nDone.",
                  False, (True, True, True)),
                 ("truncated", "Plan.\n" + blk(wrong) + "\n", "Wait, the loop is wrong.\n```python\n" + right[:40], False, (False, False, False)),
                 ("no-code row", "", "I cannot solve this.", False, (False, False, False)),
                 ("no-code prefix", "Let me think about it.", " The answer is 3.", False, (False, False, False))]
        st = sc.batch([c[1] for c in cases], [c[2] for c in cases], [pid] * len(cases))
        for name, pre, cont, fo, want in cases:
            s, f = sc.score(pre, cont, pid), sc.first_ok(pre, pid)
            got = (s["reopen"], s["revised"], s["final_correct"])
            good = got == want and f == fo and set(s) == keys and s["broke"] == (not s["final_correct"]); fails += not good
            print(f"  {pid:32s} {name:14s} reopen/revised/final={got} first_ok={f} {'OK' if good else 'UNEXPECTED ' + str(want)}")
        print(f"  {pid}: batch {st}")
    # timing: 256 rows = 32 prefixes x 8 continuations on 8 problems; ~40% of the rows write a new (distinct) block
    sc2 = CodeScorer()
    tp = _small(meta, "lcb", "stdin", 3, 15) + _small(meta, "lcb", "func", 2, 15) + _small(meta, "code_contests", "stdin", 3, 15)
    pre, cont, ref = [], [], []
    for j, pid in enumerate(tp):
        right, wrong = _oracle(sc2._prob(pid))
        for q in range(4):
            first = right if q % 2 == 0 else wrong
            for k in range(8):
                kind = (j + q + k) % 5            # 0,1 new block (right / wrong, distinct text); 2,3,4 no new block
                c = {0: f"Wait, let me re-check.\n{blk(right + f'  # v{j}_{q}_{k}')}", 1: f"Wait.\n{blk(wrong + f'  # v{j}_{q}_{k}')}"}.get(kind, "This is correct.")
                pre.append(f"Plan {q}.\n{blk(first + f'  # p{q}')}\n"); cont.append(c); ref.append(pid)
    t0 = time.time(); st = sc2.batch(pre, cont, ref)
    acc = sum(sc2.score(a, b, r)["final_correct"] for a, b, r in zip(pre, cont, ref)) / len(pre)
    t1 = time.time() - t0
    want = sum((0 if ((j + q + k) % 5) == 1 else 1 if ((j + q + k) % 5) == 0 else int(q % 2 == 0))
               for j in range(len(tp)) for q in range(4) for k in range(8)) / len(pre)
    fails += abs(acc - want) > 1e-9 or st["overrun"] > 0
    print(f"  timing: {len(pre)} rows on {len(tp)} problems, {st['programs']} distinct programs, {NRUN} runners: batch {st['seconds']}s, "
          f"batch+score {t1:.2f}s, final acc {acc:.3f} (want {want:.3f}) {'OK' if abs(acc - want) < 1e-9 else 'UNEXPECTED'}")
    print(f"SELFTEST {'PASSED' if not fails else f'FAILED ({fails})'}")
    return int(bool(fails))


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    sys.exit(__doc__)
