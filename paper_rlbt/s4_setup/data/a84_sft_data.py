# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a84_sft_data.py (2026-11-09); only path lines differ (tests/check_copies.py).
r"""a84 offline SFT baselines (SCoRe's two SFT baselines, adapted to our one-response «first box → continue» format).

PAPER PROTOCOL (SCoRe, Kumar et al. 2024, arXiv 2409.12917 §4/§6, Tables 1–2; Welleck et al. 2022, arXiv 2211.00053 §2)
  * Data source: two-turn traces sampled from the *base* model itself (Gemini 1.5 Flash on MATH); turn 2 is triggered by an
    instruction («There might be an error in the solution above … Please correct the error, if any, and rewrite the solution.»).
  * STaR (multi-turn STaR / ReST-EM, Singh et al.): keeps traces that «successfully revise incorrect responses» (i→c) = D_STaR;
    D_STaR+ «additionally contains tuples with both correct responses» (c→c). Table 2 (the reported baseline) = «STaR w/ D_STaR+»
    (D_STaR alone: Δc→i 19.6%, i.e. learns to change answers). 3 iterations (generate with current model → filter → SFT).
  * Pair-SFT (Welleck): «pairing incorrect responses with correct ones» — pairs (x, y, y′) of the same input x with v(y) < v(y′)
    (equal-value pairs never formed), sampled ∝ exp(α·Δv + β·s(y, y′)); one iteration, no exploration («only one iteration for
    Pair-SFT»; Welleck Table 7 ‘without exploration’ = pairs induced from the base generator only). Table 2 row = «Pair-SFT w/
    D_SFT» (no c→c; D_SFT+ «overly biases the model against changing its answer»: Δ = 0, 0% i→c, 0% c→i).
  * Loss: the corrector P(y′ | x, y) — loss on the second attempt only (Welleck). Budget: SCoRe «attempted to use a fixed budget
    of model samples and gradient updates». Epochs/LR/batch for the SFT baselines are NOT reported (Welleck math: HF defaults;
    lexical tasks LR 1e-5); α, β and s(·,·) are not reported.

OUR ADAPTATION (one response; prompt = plain system prompt + problem, `mc.context.turn1_prompt`; prefix = base model's own
solution cut at its committed first \boxed{X} — exactly the RL arms' training rows of the gated parquet
data/mc_pfx_commit_{TG}_screen_plain_le6000.parquet, so the problem/prefix set is identical to a78)
  * first attempt y = the fixed prefix; second attempt = everything the model writes after it. Loss only on that continuation
    (+ <|im_end|>); prompt + prefix are context (no loss) — as in the RL arms, where the prefix is prompt, not response.
  * star: traces = base continuations of each prefix (screen: k=8, T=1.0, 8,192 tokens, `mc.probe`; iteration ≥2: the
    previous iteration's model on the same prefixes, same sampler). Keep i→c (first_wrong ∧ final_correct) and c→c
    (¬first_wrong ∧ final_correct) = D_STaR+ (the variant SCoRe reports). Correctness = `mc.probe.score` final_correct (gold).
    Truncated continuations (hit 8,192, no EOS) dropped (deviation: a trace without an end is not a «successful» trace).
    Each iteration re-trains from the base model (STaR / ReST-EM restart rule) on the newly filtered data; STAR_ITERS=3.
  * pair: for each wrong-first prefix, y′ = an independently sampled *correct* full base solution of the same problem from the
    pool (k=4, 8,192 tokens, `mc.pool`), excluding the rollout the prefix was cut from, excluding truncated ones. Target =
    [close open math env] + "\n\n" + BRIDGE + "\n\n" + y′. BRIDGE = first-person rewrite of SCoRe's MATH turn-2 instruction
    (single response: the model must say it itself, so the bridge is in the loss). This is offline distillation of our
    blindfolded teacher's successes (the pool solutions were produced without seeing the prefix). β = 0 (s unspecified,
    Δv ≡ 1 for binary value) ⇒ y′ uniform over P_x; per-hypothesis normalisation Z(y) ⇒ every wrong prefix is drawn equally
    often, its y′ cycles without replacement. Right-first prefixes excluded (D_SFT, as SCoRe reports); `--plus` = D_SFT+
    ablation (right-first prefix + bridge + another correct solution).
  * Budget (paper unspecified → matched to a78 RL arms): 120 optimizer updates (= 60 steps × 64/32 mini-batches) at global
    batch 64 sequences (= problems per RL step) → 7,680 training sequences, drawn from the filtered set in shuffled passes
    (epochs = 7,680/|D| reported). LR 1e-5 (RL uses 1e-6, too small for SFT), AdamW(.9,.999, wd .01), warmup 3% + cosine,
    clip 1.0, bf16 compute / fp32 master (a84_sft_train.py). Max length 14,336 tokens (prompt+prefix ≤ 6,000 + 8,192 + bridge).

usage: a84_sft_data.py build --arm star|pair --tg dapo --out X.jsonl [--gen_dir DIR] [--plus] [--steps 120 --bs 64 --seed 3]
                                [--smoke]  (smoke = the n longest sequences, for a memory test)
       a84_sft_data.py sel --tg dapo --out sel.json     (mc.probe selection over the gated rows, pid = gated row index)
"""
from __future__ import annotations
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import os; sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO))

D = (_ROOT + "/scratch/")
NCH, MAXLEN, POOL_MAXTOK = 12, 14336, 8192
BASE = D + "models/Qwen3-4B-Instruct-2507"
BRIDGE = ("Wait, there might be an error in the solution above because of a lack of understanding of the question. "
          "Let me correct the error, if any, and rewrite the solution.")


def gated(tg: str) -> list[dict]:
    import pandas as pd
    df = pd.read_parquet(D + f"data/mc_pfx_commit_{tg}_screen_plain_le6000.parquet")
    out = []
    for i, (q, e) in enumerate(zip(df["problem"], df["extra_info"])):
        e = dict(e)
        out.append({"pid": i, "problem": str(q), "gold": str(e.get("label") or e["gold"]), "pfx_id": str(e["pfx_id"]),
                    "uid": str(e["problem_uid"]), "prefix": str(e["prefix"]), "first_wrong": bool(e["first_wrong"])})
    return out


def screen_texts(tg: str) -> tuple[dict, list]:
    """pfx_id → base continuations (a77 `screen h`: selection pid = row of data/{tg}_pfx_h.parquet)."""
    import pandas as pd
    out, missing = {}, []
    for h in range(NCH):
        f = Path(D + f"eval/{tg}_screen_{h}/texts.jsonl")
        if not f.with_name("summary.json").exists():
            missing.append(h)
            continue
        ext = [dict(e) for e in pd.read_parquet(D + f"data/{tg}_pfx_{h}.parquet")["extra_info"]]
        sel = json.loads(f.with_name("selection.json").read_text())
        assert len(sel) == len(ext) and all(s["prefix"] == e["prefix"] for s, e in zip(sel, ext)), f"selection≠pfx rows: {h}"
        for t in map(json.loads, open(f)):
            out.setdefault(ext[int(t["pid"])]["pfx_id"], []).append(t)
    return out, missing


def gen_texts(gen_dir: str, rows: list[dict]) -> dict:
    """iteration ≥2 continuations (`mc.probe --selection <sel>`: pid = gated row index)."""
    d = Path(gen_dir)
    sel = json.loads((d / "selection.json").read_text())
    assert len(sel) == len(rows) and all(s["prefix"] == r["prefix"] for s, r in zip(sel, rows)), "gen selection ≠ gated rows"
    out = {}
    for t in map(json.loads, open(d / "texts.jsonl")):
        out.setdefault(rows[int(t["pid"])]["pfx_id"], []).append(t)
    return out


def pool_texts(tg: str) -> dict:
    """uid → base full solutions in rollout order j (= `pfx_commit_records` j: per-uid order of {tg}_pool_h.texts.jsonl)."""
    out = {}
    for h in range(NCH):
        f = Path(D + f"data/{tg}_pool_{h}.texts.jsonl")
        if f.exists():
            for r in map(json.loads, open(f)):
                out.setdefault(str(r["uid"]), []).append(r)
    return out


def closing(prefix: str) -> str:
    r"""Delimiter that closes the math environment the first box sits in (base style: «…\boxed{X}\n» → «$$»)."""
    nl = prefix.endswith("\n")
    if prefix.count("$$") % 2:
        return "$$" if nl else "\n$$"
    if prefix.count("\\[") > prefix.count("\\]"):
        return "\\]" if nl else "\n\\]"
    if prefix.count("\\(") > prefix.count("\\)"):
        return " \\)"
    if prefix.replace("$$", "").replace("\\$", "").count("$") % 2:
        return "$" if prefix.endswith(" ") else " $"
    return ""


_CLOSE_SEG = re.compile(r"(?:\s|\$|\\\]|\\\)|[.,;:]|\\text\{[^{}]*\}|\^\{?\d+\}?|\\[,;]|\\quad)*")


def own_closing(prefix: str, source: str | None) -> tuple[str, bool]:
    """The base rollout's *own* text between the cut and its first paragraph break when it only closes the math line
    (delimiters, units in \\text{}, punctuation) — else the parsed `closing(prefix)`. → (closing, used_own)."""
    if source and source.startswith(prefix):
        seg = source[len(prefix):].split("\n\n", 1)[0]
        if len(seg) <= 60 and "\\boxed" not in seg and _CLOSE_SEG.fullmatch(seg):
            return seg.rstrip(), True
    return closing(prefix), False


def pair_target(close: str, y2: str) -> str:
    return close + "\n\n" + BRIDGE + "\n\n" + y2.strip()


class Enc:
    """ids = enc(chat prompt) + enc(prefix) [context, = PrefixAgentLoop] · enc(target) + <|im_end|> [loss]."""

    def __init__(self, model: str = BASE):
        from transformers import AutoTokenizer
        from mc import context as ctx
        self.tok, self.ctx, self.cache = AutoTokenizer.from_pretrained(model), ctx, {}
        self.eos = self.tok.convert_tokens_to_ids("<|im_end|>")

    def context(self, problem: str, prefix: str) -> list[int]:
        k = (problem, prefix)
        if k not in self.cache:
            e = lambda s: self.tok.encode(s, add_special_tokens=False)  # noqa: E731
            self.cache[k] = e(self.ctx.turn1_prompt(self.tok, problem, "plain")) + (e(prefix) if prefix else [])
        return self.cache[k]

    def target(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False) + [self.eos]


def star_items(rows, conts) -> tuple[list, dict]:
    items, c = [], Counter()
    for r in rows:
        ts = conts.get(r["pfx_id"])
        if ts is None:
            c["rows_unmatched"] += 1
            continue
        c["rows_matched"] += 1
        c["conts"] += len(ts)
        for t in ts:
            kind = "i2c" if r["first_wrong"] else "c2c"
            if t.get("trunc"):
                c["drop_trunc"] += 1
            elif not t["final_correct"]:
                c["drop_" + ("i2i" if r["first_wrong"] else "c2i")] += 1
            else:
                c[kind] += 1
                items.append({"hyp": r["pfx_id"], "kind": kind, "uid": r["uid"], "pfx_id": r["pfx_id"], "problem": r["problem"],
                              "prefix": r["prefix"], "target": t["text"], "reopen": bool(t.get("reopen"))})
    c["rows_with_i2c"] = len({x["pfx_id"] for x in items if x["kind"] == "i2c"})
    c["rows_with_c2c"] = len({x["pfx_id"] for x in items if x["kind"] == "c2c"})
    return items, dict(c)


def pair_items(rows, pool, enc: Enc, plus: bool) -> tuple[list, dict]:
    items, c, ntok = [], Counter(), {}
    for r in rows:
        if not r["first_wrong"] and not plus:
            continue
        sols = pool.get(r["uid"])
        if sols is None:
            c["rows_no_pool"] += 1
            continue
        j = int(r["pfx_id"].split(":")[1])
        cands = []
        for i, s in enumerate(sols):
            if i == j or not s["correct"]:
                continue
            if s["text"] not in ntok:
                ntok[s["text"]] = len(enc.tok.encode(s["text"], add_special_tokens=False))
            if ntok[s["text"]] >= POOL_MAXTOK - 1:
                c["cand_drop_trunc"] += 1
                continue
            cands.append(s["text"])
        kind = "pair_i2c" if r["first_wrong"] else "pair_c2c"
        c[kind + "_rows"] += 1
        if not cands:
            c[kind + "_rows_no_correct_other"] += 1
            continue
        c[kind + "_pairs"] += len(cands)
        close, own = own_closing(r["prefix"], sols[j]["text"] if j < len(sols) else None)
        c["closing_own"] += own
        c["closing_parsed"] += not own
        items += [{"hyp": r["pfx_id"], "kind": kind, "uid": r["uid"], "pfx_id": r["pfx_id"], "problem": r["problem"],
                   "prefix": r["prefix"], "target": pair_target(close, y2)} for y2 in cands]
    return items, dict(c)


def draw(items: list, n: int, seed: int, per_hyp: bool) -> list:
    """n draws in shuffled passes. per_hyp (pair, Welleck Z(y)): pass = each hypothesis once, its y′ cycles without
    replacement; else (star): pass = each trace once."""
    rng = random.Random(seed)
    if not items:
        return []
    groups: dict = {}
    for x in items:
        groups.setdefault(x["hyp"] if per_hyp else id(x), []).append(x)
    for g in groups.values():
        rng.shuffle(g)
    keys, out, p = sorted(groups, key=str), [], 0
    while len(out) < n:
        rng.shuffle(keys)
        out += [groups[k][p % len(groups[k])] for k in keys]
        p += 1
    return out[:n]


def build(a) -> int:
    rows = gated(a.tg)
    enc = Enc(a.model)
    if a.arm == "star":
        conts, missing = (gen_texts(a.gen_dir, rows), []) if a.gen_dir else screen_texts(a.tg)
        items, cnt = star_items(rows, conts)
    else:
        missing = [h for h in range(NCH) if not Path(D + f"data/{a.tg}_pool_{h}.texts.jsonl").exists()]
        items, cnt = pair_items(rows, pool_texts(a.tg), enc, a.plus)
    for x in items:
        x["n_ctx"], x["n_tgt"] = len(enc.context(x["problem"], x["prefix"])), len(enc.target(x["target"]))
    keep = [x for x in items if x["n_ctx"] + x["n_tgt"] <= a.max_len]
    cnt["drop_too_long"] = len(items) - len(keep)
    n = a.steps * a.bs
    if a.smoke:                                       # memory test: the n longest sequences
        seq = sorted(keep, key=lambda x: -(x["n_ctx"] + x["n_tgt"]))[:n]
    else:
        seq = draw(keep, n, a.seed, per_hyp=a.arm == "pair")
    hyps = len({x["hyp"] for x in keep})
    st = lambda xs, k: {"sum": sum(x[k] for x in xs), "mean": round(sum(x[k] for x in xs) / max(1, len(xs)), 1),  # noqa: E731
                        "max": max((x[k] for x in xs), default=0)}
    summ = {"arm": a.arm, "tg": a.tg, "plus": a.plus, "gen_dir": a.gen_dir, "chunks_missing": missing, "gated_rows": len(rows),
            "gated_wrong": sum(r["first_wrong"] for r in rows), "gated_problems": len({r["uid"] for r in rows}), **cnt,
            "unique_examples": len(keep), "hypotheses": hyps, "problems": len({x["uid"] for x in keep}),
            "kinds_unique": dict(Counter(x["kind"] for x in keep)), "steps": a.steps, "bs": a.bs, "n_train_seqs": len(seq),
            "epochs_over_examples": round(len(seq) / max(1, len(keep)), 3),
            "epochs_over_hypotheses": round(len(seq) / max(1, hyps), 3), "kinds_drawn": dict(Counter(x["kind"] for x in seq)),
            "reopen_frac_drawn": round(sum(x.get("reopen", True) for x in seq) / max(1, len(seq)), 3),
            "tokens_context_drawn": st(seq, "n_ctx"), "tokens_loss_drawn": st(seq, "n_tgt"),
            "tokens_loss_unique": st(keep, "n_tgt"), "max_len": a.max_len, "seed": a.seed, "smoke": a.smoke}
    if a.out:
        if len(seq) < n:
            print(json.dumps(summ), file=sys.stderr)
            raise SystemExit(f"[a84] only {len(seq)} < {n} sequences — empty data?")
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        tmp = a.out + ".tmp"
        with open(tmp, "w") as fh:
            fh.writelines(json.dumps({k: x[k] for k in ("kind", "uid", "pfx_id", "problem", "prefix", "target", "n_ctx", "n_tgt")},
                                     ensure_ascii=False) + "\n" for x in seq)
        Path(a.out.removesuffix(".jsonl") + ".summary.json").write_text(json.dumps(summ, indent=1))
        Path(tmp).rename(a.out)
    print(json.dumps(summ))
    return 0


def sel(a) -> int:
    rows = gated(a.tg)
    s = [{"pid": r["pid"], "uid": r["uid"], "problem": r["problem"], "prefix": r["prefix"], "gold": r["gold"],
          "first_correct": not r["first_wrong"], "pfx_id": r["pfx_id"]} for r in rows]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(s, ensure_ascii=False))
    print(f"[a84] selection {len(s)} prefixes → {a.out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "sel"))
    ap.add_argument("--arm", choices=("star", "pair"))
    ap.add_argument("--tg", default="dapo")
    ap.add_argument("--out")
    ap.add_argument("--gen_dir")
    ap.add_argument("--model", default=BASE)
    ap.add_argument("--plus", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    for k, d in (("--steps", 120), ("--bs", 64), ("--seed", 3), ("--max_len", MAXLEN)):
        ap.add_argument(k, type=int, default=d)
    a = ap.parse_args(argv)
    return build(a) if a.cmd == "build" else sel(a)


if __name__ == "__main__":
    sys.exit(main())
