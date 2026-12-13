#!/usr/bin/env python
r"""a263 shard outputs (code_pool/gen/shard_*.jsonl) -> RLBT parquet for the code track (12-10, docs/CODE_TRACK_DESIGN.md).
Same columns, extra_info keys and arrow types as the math parquet (written with its schema). Rows = base samples of problems
whose first-block pass count is in --rule (default 1-3 of 4), with a closed first block that is committed (the only block, or
followed by prose before the next block), cut at the token end of the first block's closing line (mc.pool._tok_end), and
problem prompt + prefix <= --max_prompt tokens. first_wrong = not a263 first_pass (all tests), sample_weight = weight =
N / (2 x class size) (each class sums to N/2), gold = label = pid, prompt variant code_user, route_blind True.
usage: build_code_pfx.py --out /hdd_data/seungpil/scratch/data/mc_pfx_code_route.parquet [--gen DIR] [--rule 1-3]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts" / "launch")]
import a262_code_probe as P  # noqa: E402
from mc import context as ctx  # noqa: E402
from mc.pool import _tok_end  # noqa: E402

POOL = Path("/hdd_data/seungpil/scratch/data/code_pool")
MATH = "/hdd_data/seungpil/scratch/data/mc_pfx_hedge_route.parquet"
MODEL = "/hdd_data/seungpil/scratch/models/Qwen3-4B-Instruct-2507"
VARIANT = "code_user"


def cut_end(text: str, tok) -> int | None:
    """End of the first closed python block + the rest of its line (non-space), pushed to the token end; None = no block."""
    m = P.BLOCK_RE.search(text)
    if not m:
        return None
    nl = text.find("\n", m.end())
    return _tok_end(text, m.end() + len(text[m.end():nl if nl >= 0 else len(text)].rstrip()), tok)


def committed(text: str) -> bool:
    """First block = committed program: the only block, or prose (a word of >= 3 letters) before the next block."""
    ms = list(P.BLOCK_RE.finditer(text))
    return len(ms) == 1 or (len(ms) > 1 and bool(re.search(r"[A-Za-z]{3,}", text[ms[0].end():ms[1].start()])))


def agree(sigs: list) -> str:
    c = collections.Counter(s if s else f"none{j}" for j, s in enumerate(sigs)).most_common(1)[0][1]
    return "all_same" if c == len(sigs) else "split" if c >= 2 else "scattered"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--gen", default=str(POOL / "gen"))
    ap.add_argument("--pool", default=str(POOL / "pool.jsonl")); ap.add_argument("--rule", default="1-3")
    ap.add_argument("--max_prompt", type=int, default=9000); ap.add_argument("--model_path", default=MODEL)
    ap.add_argument("--math", default=MATH)
    a = ap.parse_args(argv)
    import pyarrow as pa  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415
    tok = AutoTokenizer.from_pretrained(a.model_path)
    meta = {m["pid"]: m for m in (json.loads(x) for x in open(a.pool) if x.strip())}
    probs = {}
    for f in sorted(Path(a.gen).glob("shard_*.jsonl")):
        for x in open(f):
            if x.strip():
                r = json.loads(x); probs[r["pid"]] = r   # noqa: E702
    if not probs:
        raise SystemExit(f"[build_code_pfx] no shard_*.jsonl rows in {a.gen}")
    lo, hi = map(int, a.rule.split("-"))
    rules = {}
    for rl in sorted({a.rule, "0-3", "1-3", "1-4"}):
        x, y = map(int, rl.split("-"))
        ps = [r for r in probs.values() if x <= r["n_pass_first"] <= y]
        rules[rl] = {"problems": len(ps), "samples_with_block": sum(s["first_block_span"] is not None for r in ps for s in r["samples"])}
    drop, rows = collections.Counter(), []
    for pid in sorted(probs):
        r = probs[pid]
        if not lo <= r["n_pass_first"] <= hi:
            continue
        problem = P.prompt_text(meta[pid])
        head = len(tok.encode(ctx.turn1_prompt(tok, problem, VARIANT), add_special_tokens=False))
        for s in r["samples"]:
            e = cut_end(s["text"], tok)
            if e is None:
                drop["no_block"] += 1; continue      # noqa: E702
            if not committed(s["text"]):
                drop["first_block_not_committed"] += 1; continue   # noqa: E702
            pre = s["text"][:e]
            if head + len(tok.encode(pre, add_special_tokens=False)) > a.max_prompt:
                drop["prompt_plus_prefix_over_max_prompt"] += 1; continue   # noqa: E702
            rows.append({"pid": pid, "sample": s["sample"], "problem": problem, "prefix": pre, "first_wrong": not s["first_pass"],
                         "first": P.BLOCK_RE.search(pre).group(1).strip(), "difficulty": r["difficulty"], "source": r["source"],
                         "state": agree([x["pub_sig_first"] for x in r["samples"]])})
    n, nw = len(rows), sum(x["first_wrong"] for x in rows)
    if not n or nw in (0, n):
        raise SystemExit(f"[build_code_pfx] need both classes: rows {n}, first_wrong {nw}")
    idx = {p: i for i, p in enumerate(sorted({x["pid"] for x in rows}))}
    recs = []
    for x in rows:
        w = n / (2 * (nw if x["first_wrong"] else n - nw))
        ei = {"problem": x["problem"], "gold": x["pid"], "level": x["difficulty"], "subject": x["source"], "prompt_variant": VARIANT,
              "forced_redirect": 0, "pfx_id": f"{x['pid']}:{x['sample']}:0", "problem_uid": x["pid"], "problem_idx": idx[x["pid"]],
              "prefix": x["prefix"], "first_answer": hashlib.sha1(x["first"].encode()).hexdigest()[:12], "label": x["pid"],
              "first_wrong": bool(x["first_wrong"]), "weight": w, "box_k": 0, "commit_weight": 1.0, "sample_weight": w,
              "p_succ": float("nan"), "src": "code_" + x["source"], "succ_bank": [], "fail_bank": [], "route_blind": True}
        recs.append({"data_source": "code", "prompt": ctx.build_math_prompt(x["problem"], VARIANT), "problem": x["problem"],
                     "gold": x["pid"], "reward_model": {"style": "rule", "ground_truth": x["pid"]}, "extra_info": ei, "state": x["state"]})
    schema = pq.read_schema(a.math).remove_metadata()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(recs, schema=schema), a.out)
    enc = lambda t: tok.encode(t, add_special_tokens=False)  # noqa: E731
    summ = {"out": a.out, "gen": a.gen, "rule": a.rule, "rules_first_block_pass_of_4": rules, "n_rows": n, "n_wrong": nw,
            "n_right": n - nw, "n_problems": len(idx), "dropped": dict(drop), "weight": {"wrong": n / (2 * nw), "right": n / (2 * (n - nw))},
            "by_source": dict(collections.Counter(x["source"] for x in rows)),
            "n_prefix_token_split_mismatch": sum(enc(ctx.turn1_prompt(tok, x["problem"], VARIANT)) + enc(x["prefix"])
                                                 != enc(ctx.turn1_prompt(tok, x["problem"], VARIANT) + x["prefix"]) for x in rows),
            "schema_from": a.math, "prompt_variant": VARIANT, "label": "gold = pool pid (tests: code_pool/tests/<pid>.json.gz)"}
    Path(a.out).with_suffix(".summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
