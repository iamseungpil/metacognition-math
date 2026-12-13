#!/usr/bin/env python
r"""a263 (12-10) CODING track — training pool + base first attempts (k=4), scored on hidden tests.

Pool (CPU, --build): LiveCodeBench code_generation_lite test.jsonl..test5.jsonl (releases v1..v5, contests 2023-05..2024-12),
  minus anything dated >= 2025-01-01 and minus the a262 test slice (test6.jsonl) by question id, title and content fingerprint;
  plus deepmind/code_contests train (CC BY 4.0; first 10 of 39 parquet shards; Codeforces, rating 800..2399, no <image> in the
  statement, no "print any" / multiple-answer problems (exact-match grading only), has a PYTHON3 reference solution, >= 5 tests;
  tests = public + private + generated up to 40). Tests go to code_pool/tests/<pid>.json.gz, metadata to code_pool/pool.jsonl.
Gen (GPU, --shard i): SAME prompt / sampling / runner as a262 (vLLM T .7 top-p .8 top-k 20 seed 11), k=4, max_new 8,192.
  Per sample: text, tokens, code blocks, first block span (+ token end), first/last block pass on all tests, outputs on the
  PUBLIC example inputs (label-free agreement proxy). Resumable: raw texts and scored problems are appended per chunk.
usage: a263_code_pool.py --build | --dry | --shard I [--nshards 4] | --summarize
"""
from __future__ import annotations

import argparse
import base64
import collections
import concurrent.futures as cf
import glob
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import statistics
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a262_code_probe as P  # noqa: E402  (loader pieces, prompt, sandbox runner; its child entry runs generated code)

LCB = Path("/hdd_data/seungpil/scratch/data/lcb")
CC = Path("/hdd_data/seungpil/scratch/data/code_contests/data")
OUT = Path("/hdd_data/seungpil/scratch/data/code_pool")
GEN = OUT / "gen"
TMP = Path("/hdd_data/seungpil/tmp/codepool")
MODEL = P.MODELS["base"]
K, MAX_NEW, SEED, CHUNK, NPAR = 4, 8192, 11, 96, 10
MAX_PROMPT_TOK, CC_MAX_TESTS, CC_RATING = 4000, 40, (800, 2399)
LCB_TRAIN = ("test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl")
MULTI_RE = re.compile(r"any of them|multiple (?:possible |valid |correct )?(?:answers|solutions)|print any|output any|"
                      r"any (?:valid|correct|possible) (?:answer|solution)|any such", re.I)


def norm_title(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def fingerprint(s: str) -> str:
    return hashlib.sha1(re.sub(r"\s+", " ", s.lower()).strip()[:400].encode()).hexdigest()


def lcb_rows(fname: str):
    for line in open(LCB / fname):
        r = json.loads(line)
        priv = P._StrOnly(io.BytesIO(zlib.decompress(base64.b64decode(r["private_test_cases"])))).load()
        yield r, json.loads(r["public_test_cases"]), json.loads(priv)


def cc_rows():
    import pyarrow.parquet as pq  # noqa: PLC0415
    cols = ["name", "description", "public_tests", "private_tests", "generated_tests", "source", "cf_rating", "cf_contest_id",
            "solutions", "input_file", "output_file"]
    for f in sorted(glob.glob(str(CC / "train-*.parquet"))):
        yield from pq.read_table(f, columns=cols).to_pylist()


# ---------------------------------------------------------------- pool build (CPU)
def build() -> int:
    from transformers import AutoTokenizer  # noqa: PLC0415
    tok = AutoTokenizer.from_pretrained(MODEL)
    test_ids, test_titles, test_fp = set(), set(), set()
    for r, _, _ in lcb_rows("test6.jsonl"):
        test_ids.add(r["question_id"]); test_titles.add(norm_title(r["question_title"])); test_fp.add(fingerprint(r["question_content"]))
    (OUT / "tests").mkdir(parents=True, exist_ok=True)
    pool, drop, seen_t, seen_fp = [], collections.Counter(), set(), set()

    def add(meta: dict, tests: list[dict]) -> None:
        t, fp = norm_title(meta["title"]), fingerprint(meta["content"])
        if meta.get("qid") in test_ids or t in test_titles or fp in test_fp:
            drop[f"{meta['source']}_overlap_test_slice"] += 1; return
        if t in seen_t or fp in seen_fp:
            drop[f"{meta['source']}_duplicate"] += 1; return
        ptok = len(tok.encode(tok.apply_chat_template([{"role": "user", "content": P.prompt_text(meta)}], tokenize=False,
                                                      add_generation_prompt=True), add_special_tokens=False))
        if ptok > MAX_PROMPT_TOK:
            drop[f"{meta['source']}_prompt_too_long"] += 1; return
        seen_t.add(t); seen_fp.add(fp)
        meta.update(prompt_tok=ptok, n_tests=len(tests))
        with gzip.open(OUT / "tests" / f"{meta['pid']}.json.gz", "wt", compresslevel=1) as f:
            json.dump(tests, f)
        pool.append(meta)

    for fname in LCB_TRAIN:
        for r, pub, priv in lcb_rows(fname):
            if r["contest_date"][:10] >= "2025-01-01":
                drop["lcb_dated_2025"] += 1; continue
            tests = pub + priv
            meta_j = json.loads(r["metadata"] or "{}")
            add({"pid": f"lcb_{r['question_id']}", "source": "lcb", "release_file": fname, "qid": r["question_id"],
                 "title": r["question_title"], "content": r["question_content"], "date": r["contest_date"][:10],
                 "platform": r["platform"], "difficulty": r["difficulty"], "rating": None, "starter": r["starter_code"],
                 "mode": "stdin" if tests[0]["testtype"] == "stdin" else "func", "func": meta_j.get("func_name", ""),
                 "n_public": len(pub), "ref_solution": None}, tests)
    for r in cc_rows():
        if r["source"] != 2:
            drop["cc_not_codeforces"] += 1; continue
        why = ("image" if "<image>" in r["description"] else "multi_answer" if MULTI_RE.search(r["description"]) else
               "file_io" if (r["input_file"] or r["output_file"]) else
               "rating" if not CC_RATING[0] <= (r["cf_rating"] or 0) <= CC_RATING[1] else
               "no_py3_solution" if 3 not in r["solutions"]["language"] else "no_public" if not r["public_tests"]["input"] else "")
        tests = [{"input": i, "output": o, "testtype": "stdin"} for g in ("public_tests", "private_tests", "generated_tests")
                 for i, o in zip(r[g]["input"], r[g]["output"])][:CC_MAX_TESTS]
        why = why or ("few_tests" if len(tests) < 5 else "")
        if why:
            drop[f"cc_{why}"] += 1; continue
        rt = r["cf_rating"]
        add({"pid": "cc_" + re.sub(r"[^A-Za-z0-9]", "_", r["name"]), "source": "code_contests", "qid": r["name"],
             "title": r["name"].split(". ", 1)[-1], "content": r["description"], "date": None, "platform": "codeforces",
             "difficulty": "easy" if rt < 1200 else "medium" if rt < 2000 else "hard", "rating": rt, "starter": "",
             "mode": "stdin", "func": "", "n_public": len(r["public_tests"]["input"]),
             "ref_solution": r["solutions"]["solution"][r["solutions"]["language"].index(3)]}, tests)
    pool.sort(key=lambda m: m["pid"])
    with open(OUT / "pool.jsonl", "w") as f:
        f.writelines(json.dumps(m) + "\n" for m in pool)
    st = {"n": len(pool), "dropped": dict(drop), "files": {"pool": str(OUT / "pool.jsonl"), "tests": str(OUT / "tests")},
          "test_slice_excluded": "LCB test6.jsonl (2025-01..04, 175) by qid/title/content + all LCB dated >= 2025-01-01",
          "by_source": {}}
    for s in ("lcb", "code_contests"):
        ms = [m for m in pool if m["source"] == s]
        nt = sorted(m["n_tests"] for m in ms)
        dates = [m["date"] for m in ms if m["date"]]
        st["by_source"][s] = {
            "n": len(ms), "difficulty": dict(collections.Counter(m["difficulty"] for m in ms)),
            "mode": dict(collections.Counter(m["mode"] for m in ms)), "platform": dict(collections.Counter(m["platform"] for m in ms)),
            "tests_per_problem": {"min": nt[0], "median": nt[len(nt) // 2], "max": nt[-1], "share_ge5": sum(x >= 5 for x in nt) / len(nt)},
            "date_range": [min(dates), max(dates)] if dates else "Codeforces contests (CodeContests, <= 2021)",
            "rating": dict(sorted(collections.Counter((m["rating"] // 400) * 400 for m in ms if m["rating"]).items())),
            "ref_solution": sum(bool(m["ref_solution"]) for m in ms),
            "licence": "livecodebench/code_generation_lite (HF tag license:cc; problems from LeetCode/AtCoder/Codeforces)" if s == "lcb"
            else "deepmind/code_contests CC BY 4.0"}
    pt = sorted(m["prompt_tok"] for m in pool)
    st["prompt_tok"] = {"median": pt[len(pt) // 2], "max": pt[-1]}
    (OUT / "stats.json").write_text(json.dumps(st, indent=1))
    print(json.dumps(st, indent=1))
    return 0


# ---------------------------------------------------------------- shared helpers
def load_pool() -> list[dict]:
    return [json.loads(x) for x in open(OUT / "pool.jsonl")]


def materialize(meta: dict, run_dir: Path) -> dict:
    """Pool row -> a262 problem dict (tests loaded, stdin inputs written as files under run_dir)."""
    with gzip.open(OUT / "tests" / f"{meta['pid']}.json.gz", "rt") as f:
        tests = json.load(f)
    p = {**meta, "tests": tests}
    if p["mode"] == "stdin":
        d = run_dir / "inputs" / p["pid"]; d.mkdir(parents=True, exist_ok=True)
        for i, t in enumerate(tests):
            fp = d / f"{i}.in"; fp.write_text(t["input"]); t["in_path"] = str(fp)
    return p


def public_sig(p: dict, code: str, wd: Path) -> str:
    """Hash of the program's outputs on the PUBLIC example inputs (label-free; expected outputs unused)."""
    outs = []
    for t in p["tests"][:p["n_public"]]:
        if p["mode"] == "stdin":
            st, out = P.run_one("stdin", code, wd, inp_path=Path(t["in_path"]))
            outs.append("\n".join(" ".join(l.split()) for l in out.strip().split("\n")) if st == "ok" else f"<{st}>")
        else:
            st, out = P.run_one("func", code, wd, func=p["func"], args_text=t["input"])
            try:
                outs.append(json.dumps(json.loads(out), sort_keys=True) if st == "ok" else f"<{st}>")
            except Exception:
                outs.append("<bad>")
    return hashlib.sha1(json.dumps(outs).encode()).hexdigest()[:16]


def score_problem(meta: dict, gens: list[dict], tok, run_dir: Path, ex: cf.ThreadPoolExecutor) -> dict:
    p = materialize(meta, run_dir)
    progs = {}
    for g in gens:
        bl = P.blocks(g["text"]); g["_bl"] = bl
        for c in ({bl[0], bl[-1]} if bl else ()):
            progs[hashlib.sha1(c.encode()).hexdigest()] = c

    def _w(item):
        h, code = item
        wd = run_dir / "work" / f"{p['pid']}_{h[:12]}"
        try:
            return h, P.run_tests(p, code, wd), public_sig(p, code, wd)
        finally:
            shutil.rmtree(wd, ignore_errors=True)
    res = {h: (r, s) for h, r, s in ex.map(_w, progs.items())}
    none = ({"pass": False, "n_pass": 0, "n_tests": len(p["tests"]), "fail": "no_block"}, None)
    samples = []
    for j, g in enumerate(gens):
        bl, text = g.pop("_bl"), g["text"]
        f, l = (res[hashlib.sha1(bl[0].encode()).hexdigest()], res[hashlib.sha1(bl[-1].encode()).hexdigest()]) if bl else (none, none)
        m = P.BLOCK_RE.search(text)
        span = [m.start(), m.end()] if m else None
        end_tok = None
        if m:
            offs = tok(text, return_offsets_mapping=True, add_special_tokens=False)["offset_mapping"]
            end_tok = next((t + 1 for t, (x, y) in enumerate(offs) if x < m.end() <= y), None)
        samples.append({"sample": j, "text": text, "n_tok": g["n_tok"], "truncated": g["truncated"], "n_blocks": len(bl),
                        "first_block_span": span, "first_block_end_tok": end_tok, "revised": bool(bl) and bl[0] != bl[-1],
                        "first_pass": f[0]["pass"], "first_n_pass": f[0]["n_pass"], "first_fail": f[0]["fail"],
                        "last_pass": l[0]["pass"], "last_n_pass": l[0]["n_pass"], "last_fail": l[0]["fail"],
                        "pub_sig_first": f[1], "pub_sig_last": l[1]})
    shutil.rmtree(run_dir / "inputs" / p["pid"], ignore_errors=True)
    return {"pid": p["pid"], "source": p["source"], "difficulty": p["difficulty"], "mode": p["mode"], "n_tests": len(p["tests"]),
            "n_public": p["n_public"], "n_pass": sum(s["last_pass"] for s in samples),
            "n_pass_first": sum(s["first_pass"] for s in samples), "samples": samples}


# ---------------------------------------------------------------- dry proof (no GPU)
def dry() -> int:
    from transformers import AutoTokenizer  # noqa: PLC0415
    tok = AutoTokenizer.from_pretrained(MODEL)
    pool, run_dir, fails = load_pool(), TMP / f"dry_{os.getpid()}", 0
    pick = ([m for m in pool if m["source"] == "lcb" and m["mode"] == "stdin"][:2] + [m for m in pool if m["mode"] == "func"][:1]
            + [m for m in pool if m["source"] == "code_contests"][:2])
    print(f"pool {len(pool)} problems; unshare -rn: {P._have_unshare()}; dry on {[m['pid'] for m in pick]}")
    with cf.ThreadPoolExecutor(4) as ex:
        for meta in pick:
            p = materialize(meta, run_dir)
            pr = tok.apply_chat_template([{"role": "user", "content": P.prompt_text(p)}], tokenize=False, add_generation_prompt=True)
            print(f"-- {p['pid']} {p['mode']} {p['difficulty']} tests={len(p['tests'])} public={p['n_public']} "
                  f"prompt_tok={len(tok.encode(pr))} tail={pr[-90:]!r}")
            if p["mode"] == "stdin":
                table = {hashlib.sha256(t["input"].strip().encode()).hexdigest(): t["output"] for t in p["tests"]}
                right = ("import sys,hashlib\nT=" + repr(table) + "\nprint(T[hashlib.sha256(sys.stdin.read().strip()"
                         ".encode()).hexdigest()],end='')\n")
                wrong = "import sys\nsys.stdin.read()\nprint(-12345)\n"
            else:
                table = {hashlib.sha256(json.dumps([json.loads(x) for x in t["input"].split("\n") if x.strip()]).encode())
                         .hexdigest(): t["output"] for t in p["tests"]}
                right = ("import json,hashlib\nT=" + repr(table) + "\nclass Solution: pass\ndef _f(self,*a): return "
                         "json.loads(T[hashlib.sha256(json.dumps(list(a)).encode()).hexdigest()])\nsetattr(Solution,"
                         + repr(p["func"]) + ",_f)\n")
                wrong = f"class Solution:\n    def {p['func']}(self, *a):\n        return -12345\n"
            # full scoring path on 3 fake samples: correct program / wrong program / revised wrong -> correct / no block
            fake = [{"text": f"Plan.\n```python\n{right}```\nDone.", "n_tok": 1, "truncated": False},
                    {"text": f"```python\n{wrong}```", "n_tok": 1, "truncated": False},
                    {"text": f"```python\n{wrong}```\nWait, check the example.\n```python\n{right}```", "n_tok": 1, "truncated": False},
                    {"text": "no code", "n_tok": 1, "truncated": True}]
            t0 = time.time(); r = score_problem(meta, fake, tok, run_dir, ex)
            got = [(s["first_pass"], s["last_pass"], s["n_blocks"], s["revised"]) for s in r["samples"]]
            want = [(True, True, 1, False), (False, False, 1, False), (False, True, 2, True), (False, False, 0, False)]
            sig_ok = r["samples"][0]["pub_sig_last"] == r["samples"][2]["pub_sig_last"] != r["samples"][1]["pub_sig_last"]
            good = got == want and sig_ok and r["n_pass"] == 2; fails += not good
            print(f"   right/wrong/revised/none -> {got} n_pass={r['n_pass']} pub_sig_agree={sig_ok} "
                  f"first_block_end_tok={r['samples'][0]['first_block_end_tok']} {time.time() - t0:.1f}s {'OK' if good else 'UNEXPECTED'}")
            if p["ref_solution"]:
                p = materialize(meta, run_dir)   # score_problem removed this problem's input files
                t0 = time.time(); rr = P.run_tests(p, p["ref_solution"], run_dir / "work" / "ref")
                print(f"   CodeContests reference solution: pass={rr['pass']} ({rr['n_pass']}/{rr['n_tests']} {rr['fail']}) "
                      f"{time.time() - t0:.1f}s (info)")
    wd, inp = run_dir / "work" / "sandbox", run_dir / "empty.in"; wd.mkdir(parents=True, exist_ok=True); inp.write_text("")
    for name, code, want in (("loop", "while True: pass\n", "timeout"), ("membomb", "x = bytearray(3 * 1024**3)\nprint('A')\n", "rte"),
                             ("net", "import socket\ntry:\n s=socket.create_connection(('1.1.1.1',53),timeout=3);print('NET_OPEN')\n"
                                     "except Exception:\n print('NET_BLOCKED')\n", "NET_BLOCKED")):
        st, out = P.run_one("stdin", code, wd, inp_path=inp)
        got = out.strip() if st == "ok" else st; fails += got != want
        print(f"   sandbox {name:8s} -> {got} {'OK' if got == want else 'UNEXPECTED'}")
    shutil.rmtree(run_dir, ignore_errors=True)
    print(f"DRY {'PASSED' if not fails else f'FAILED ({fails})'}")
    return int(bool(fails))


# ---------------------------------------------------------------- generation shard (GPU)
def shard(i: int, n: int) -> int:
    from vllm import LLM, SamplingParams  # noqa: PLC0415
    GEN.mkdir(parents=True, exist_ok=True)
    pool = [m for j, m in enumerate(load_pool()) if j % n == i]
    out_f, raw_f = GEN / f"shard_{i}.jsonl", GEN / f"raw_{i}.jsonl"
    done = {json.loads(x)["pid"] for x in open(out_f)} if out_f.exists() else set()
    raw = {}
    if raw_f.exists():
        for x in open(raw_f):
            try:
                r = json.loads(x); raw[r["pid"]] = r["gens"]
            except json.JSONDecodeError:   # torn last line after a kill
                pass
    todo = [m for m in pool if m["pid"] not in done]
    print(f"[a263] shard {i}/{n}: {len(pool)} problems, done {len(done)}, raw-only {len(set(raw) - done)}, todo {len(todo)}", flush=True)
    if not todo:
        return 0
    run_dir = TMP / f"shard{i}_{os.getpid()}"
    llm = LLM(model=MODEL, dtype="bfloat16", seed=SEED, gpu_memory_utilization=0.85, max_model_len=MAX_NEW + MAX_PROMPT_TOK + 256)
    tok = llm.get_tokenizer()
    from transformers import AutoTokenizer  # noqa: PLC0415
    stok = AutoTokenizer.from_pretrained(MODEL)   # scorer thread gets its own tokenizer (Rust tokenizers are not thread-safe)
    sp = SamplingParams(n=K, temperature=0.7, top_p=0.8, top_k=20, max_tokens=MAX_NEW, seed=SEED)
    runners = cf.ThreadPoolExecutor(NPAR); scorer = cf.ThreadPoolExecutor(1); pending = []

    def _score(chunk: list[dict]) -> int:
        with open(out_f, "a") as f:
            for m in chunk:
                f.write(json.dumps(score_problem(m, raw[m["pid"]], stok, run_dir, runners)) + "\n"); f.flush()
        return len(chunk)
    t0, ndone = time.time(), 0
    ready = [m for m in todo if m["pid"] in raw]
    if ready:
        pending.append(scorer.submit(_score, ready))
    need = [m for m in todo if m["pid"] not in raw]
    for c in range(0, len(need), CHUNK):
        chunk = need[c:c + CHUNK]
        prompts = [tok.apply_chat_template([{"role": "user", "content": P.prompt_text(m)}], tokenize=False,
                                           add_generation_prompt=True) for m in chunk]
        outs = llm.generate(prompts, sp)
        with open(raw_f, "a") as f:
            for m, o in zip(chunk, outs):
                raw[m["pid"]] = [{"text": x.text, "n_tok": len(x.token_ids), "truncated": x.finish_reason == "length"} for x in o.outputs]
                f.write(json.dumps({"pid": m["pid"], "gens": raw[m["pid"]]}) + "\n")
        pending.append(scorer.submit(_score, chunk))
        ndone += sum(x.result() for x in pending if x.done()); pending = [x for x in pending if not x.done()]
        print(f"[a263] shard {i}: generated {c + len(chunk)}/{len(need)} scored {ndone} {time.time() - t0:.0f}s", flush=True)
    for x in pending:
        ndone += x.result()
    runners.shutdown(); scorer.shutdown(); shutil.rmtree(run_dir, ignore_errors=True)
    print(f"[a263] shard {i} finished: scored {ndone} problems in {time.time() - t0:.0f}s", flush=True)
    return 0


# ---------------------------------------------------------------- summary
def agree(sigs: list) -> str:
    c = collections.Counter(s if s else f"none{j}" for j, s in enumerate(sigs)).most_common(1)[0][1]
    return "all_same" if c == len(sigs) else "split" if c >= 2 else "scattered"


def summarize() -> int:
    rows = [json.loads(x) for f in sorted(GEN.glob("shard_*.jsonl")) for x in open(f) if x.strip()]
    if not rows:
        print("[a263] no shard outputs yet"); return 0
    S = [s for r in rows for s in r["samples"]]
    pct = lambda x: f"{x:.3f}"  # noqa: E731
    n = len(rows); L = [f"[a263] problems scored {n} / pool {sum(1 for _ in open(OUT / 'pool.jsonl'))} ; samples {len(S)}"]
    for key in ("n_pass", "n_pass_first"):
        h = collections.Counter(r[key] for r in rows)
        L.append(f"{key:13s} (0/1/2/3/4 of 4): " + " ".join(str(h.get(k, 0)) for k in range(5))
                 + f" | mixed 1-3: {pct(sum(h.get(k, 0) for k in (1, 2, 3)) / n)}")
    for src in ("lcb", "code_contests"):
        rs = [r for r in rows if r["source"] == src]
        if rs:
            h = collections.Counter(r["n_pass_first"] for r in rs)
            L.append(f"  {src:13s} n={len(rs)} first-block n_pass 0..4: " + " ".join(str(h.get(k, 0)) for k in range(5))
                     + f" | mixed {pct(sum(h.get(k, 0) for k in (1, 2, 3)) / len(rs))} | pass@1 last {pct(sum(r['n_pass'] for r in rs) / (4 * len(rs)))}")
    L.append(f"median tokens/solution {statistics.median(s['n_tok'] for s in S):.0f} | truncated {pct(sum(s['truncated'] for s in S) / len(S))}"
             f" | no block {pct(sum(s['n_blocks'] == 0 for s in S) / len(S))} | >1 block {pct(sum(s['n_blocks'] > 1 for s in S) / len(S))}"
             f" | revised (first != last block) {pct(sum(s['revised'] for s in S) / len(S))}")
    rev = [s for s in S if s["revised"]]
    L.append(f"revised samples {len(rev)}: wrong->right {sum(not s['first_pass'] and s['last_pass'] for s in rev)}"
             f" right->wrong {sum(s['first_pass'] and not s['last_pass'] for s in rev)}")
    for which, key in (("last block", "n_pass"), ("first block", "n_pass_first")):
        sk = "pub_sig_last" if which == "last block" else "pub_sig_first"
        tab = collections.Counter((agree([s[sk] for s in r["samples"]]), r[key]) for r in rows)
        L.append(f"public-output agreement ({which}) x n_pass 0..4:")
        for a in ("all_same", "split", "scattered"):
            L.append(f"  {a:9s} " + " ".join(f"{tab.get((a, k), 0):4d}" for k in range(5)) + f" | total {sum(tab.get((a, k), 0) for k in range(5))}")
    print("\n".join(L))
    (GEN / "summary.txt").write_text("\n".join(L) + "\n")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true"); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--summarize", action="store_true"); ap.add_argument("--shard", type=int)
    ap.add_argument("--nshards", type=int, default=4)
    a = ap.parse_args()
    TMP.mkdir(parents=True, exist_ok=True)
    if a.build:
        return build()
    if a.dry:
        return dry()
    if a.summarize:
        return summarize()
    if a.shard is not None:
        return shard(a.shard, a.nshards)
    ap.error("one of --build --dry --summarize --shard")


if __name__ == "__main__":
    sys.exit(main())
