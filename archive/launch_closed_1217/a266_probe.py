"""a266 (12-12) prerequisite probe: how many mixed groups (8 continuations after the first answer, some right, some wrong) does each
(model, prompt) give on uniformly drawn DAPO problems? Generation only, no training. Pre-registered lines: docs/INTENT.md section 0.
Arms: A = 4B-Instruct-2507 + our prompt (mc `plain`; first attempts reused from std3200/gen_q4) / B = 4B-Instruct-2507 + public prompt
(mc `base_boxed`, template as is) / C = Qwen3-8B + public prompt, enable_thinking=False / D = Qwen3-4B-Base + public prompt, template as is.
usage: a266_probe.py pool | gen1 --arm B|C|D | rows --arm X | gen2 --arm X | summ --arm X | verdict | selftest
Outputs: /hdd_data/seungpil/scratch/analysis/probe_1212/[pool600.parquet, <arm>/...]. gen1/gen2 need a GPU (vLLM via mc.rollout.build_engine,
same as a265_gen.py); everything else is CPU. Each stage writes <stage>.done when complete; gen1/gen2 also resume a partial jsonl."""
import argparse, glob, json, os, random, sys
sys.path.insert(0, "/home/ubuntu/seungpil/metacognition-math")
import numpy as np
import pandas as pd

D = "/hdd_data/seungpil/scratch/"; S = D + "data/std3200/"; OUT = os.environ.get("A266_OUT", D + "analysis/probe_1212/")
MODELS = {"A": "Qwen3-4B-Instruct-2507", "B": "Qwen3-4B-Instruct-2507", "C": "Qwen3-8B", "D": "Qwen3-4B-Base"}
VARIANT = {"A": "plain", "B": "base_boxed", "C": "base_boxed", "D": "base_boxed"}
SEED = 20261212; N_POOL, N_ROWS, K1, K2 = 600, 256, 4, 8; MAX1, MAX2, MAXP = 12288, 7168, 9000
STOP = [151643, 151645]   # <|endoftext|>, <|im_end|>: already the stop set of A/B/C; for D (eos 151643 only) it adds <|im_end|>


def model(arm): return D + "models/" + MODELS[arm]


def render(arm, tok, problem):
    """Generation prompt. A = exactly the a265_gen.py / a150_gen.py call (ctx.turn1_prompt with PROMPT_VARIANT=plain)."""
    os.environ["PROMPT_VARIANT"] = VARIANT[arm]; os.environ.pop("MC_THINK", None)
    from mc import context as ctx
    if arm == "A":
        return ctx.turn1_prompt(tok, problem, "plain")
    kw = {"enable_thinking": False} if arm == "C" else {}
    return tok.apply_chat_template(ctx.build_math_prompt(problem, "base_boxed"), tokenize=False, add_generation_prompt=True, **kw)


def adir(arm):
    os.makedirs(OUT + arm, exist_ok=True); return OUT + arm + "/"


def jl(f): return [json.loads(x) for x in open(f) if x.strip()] if os.path.exists(f) else []


def done(path, info):
    open(path + ".done", "w").write(json.dumps(info) + "\n"); print(json.dumps(info), flush=True)


def cmd_pool(a):
    have = {}
    for f in sorted(glob.glob(S + "gen_q4/*.jsonl")):
        for r in jl(f):
            have[r["uid"]] = r
    pl = pd.read_parquet(S + "pool6400.parquet")
    pl = pl[pl.uid.isin(have)].reset_index(drop=True)
    probe = {str(r["uid"]) for r in json.load(open(D + "eval/probe_commit_selection.json"))}   # same separation as a265_pfx.py
    val = set(pd.read_parquet(D + "data/math_val_plain.parquet")["problem"].astype(str))
    sep = pl.uid.isin(probe) | pl.problem.isin(val)
    ok = pl[~sep].sort_values("uid").reset_index(drop=True)
    p = ok.iloc[sorted(random.Random(SEED).sample(range(len(ok)), N_POOL))].reset_index(drop=True)
    p["gold"] = p.gold.astype(str); p = p[["uid", "problem", "gold"]]
    out = OUT + "pool600.parquet"; os.makedirs(OUT, exist_ok=True)
    if os.path.exists(out):
        assert list(pd.read_parquet(out).uid) == list(p.uid), f"{out} exists with other problems"
    p.to_parquet(out, index=False)
    done(out, dict(stage="pool", with_q4=len(have), in_pool6400=len(pl), dropped_probe_or_val=int(sep.sum()), pool=len(p), seed=SEED, out=out))


def cmd_gen1(a):
    assert a.arm in "BCD", "arm A reuses std3200/gen_q4"
    from mc.rollout import build_engine
    from vllm import SamplingParams
    pool = pd.read_parquet(OUT + "pool600.parquet"); out = adir(a.arm) + "gen1.jsonl"
    have = {r["uid"] for r in jl(out)}; todo = pool[~pool.uid.isin(have)].reset_index(drop=True)
    print(f"[a266-gen1] {a.arm}: {len(have)} done, {len(todo)} todo -> {out}", flush=True)
    if len(todo):
        llm, tok = build_engine(model(a.arm), max_tokens=MAX1, gpu_util=0.80, seed=1000)
        sp = SamplingParams(n=K1, temperature=1.0, top_p=1.0, top_k=-1, max_tokens=MAX1, stop_token_ids=STOP)
        for s in range(0, len(todo), 200):
            ch = todo.iloc[s:s + 200]
            outs = llm.generate([render(a.arm, tok, p) for p in ch.problem], sp)
            with open(out, "a") as fh:
                for (_, r), o in zip(ch.iterrows(), outs):
                    fh.write(json.dumps({"uid": r.uid, "gold": r.gold, "texts": [c.text for c in o.outputs], "n_tok": [len(c.token_ids) for c in o.outputs],
                                         "finish": [c.finish_reason for c in o.outputs], "stop_reason": [c.stop_reason for c in o.outputs]}, ensure_ascii=False) + "\n")
            print(f"[a266-gen1] {s + len(ch)}/{len(todo)}", flush=True)
    rs = jl(out); assert {r["uid"] for r in rs} == set(pool.uid), "gen1 incomplete"
    nt = [n for r in rs for n in r["n_tok"]]
    done(out, dict(stage="gen1", arm=a.arm, problems=len(rs), tok_mean=round(float(np.mean(nt)), 1), cap_share=round(float(np.mean([f == "length" for r in rs for f in r["finish"]])), 4)))


def first_cut(text, tok):
    """(prefix, first answer, box index) or (None, reason, None): first of the first 8 boxes (BOX_CAP, as a265_pfx --cut first) that is not
    an intermediate value (mc.probe.intermediate_box); cut at the token end of its closing brace (mc.pool._tok_end, the recipe's cut)."""
    from mc.grade import first_spans
    from mc.pool import _tok_end
    from mc.probe import intermediate_box
    from mc.shift_check import BOX_CAP
    sp = first_spans(text)
    if not sp:
        return None, "no_box", None
    k = next((i for i, (_, s, e) in enumerate(sp[:BOX_CAP]) if not intermediate_box(text, s, e)), None)
    if k is None:
        return None, "only_intermediate_box", None
    return text[:_tok_end(text, sp[k][2], tok)], sp[k][0], k


def cmd_rows(a):
    from transformers import AutoTokenizer
    from mc.grade import grade_answer, parse_options
    tok = AutoTokenizer.from_pretrained(model(a.arm)); pool = pd.read_parquet(OUT + "pool600.parquet")
    if a.arm == "A":
        gen = {r["uid"]: r for f in sorted(glob.glob(S + "gen_q4/*.jsonl")) for r in jl(f)}
    else:
        gen = {r["uid"]: r for r in jl(adir(a.arm) + "gen1.jsonl")}
    assert set(pool.uid) <= set(gen), "first attempts missing (run gen1)"
    drop = {"no_box": 0, "only_intermediate_box": 0, "too_long": 0}; usable, no_row = {}, 0
    for r in pool.itertuples():
        for j, t in enumerate(gen[r.uid]["texts"][:K1]):
            pfx, ans, k = first_cut(t, tok)
            if pfx is None:
                drop[ans] += 1; continue
            prompt = render(a.arm, tok, r.problem)
            if len(tok.encode(prompt + pfx, add_special_tokens=False)) > MAXP:
                drop["too_long"] += 1; continue
            usable[r.uid] = dict(uid=r.uid, problem=r.problem, gold=r.gold, attempt=j, box_k=k, prefix=pfx, first_answer=ans,
                                 first_right=bool(grade_answer(ans, r.gold, parse_options(r.problem))), prompt=prompt)
            break
        else:
            no_row += 1
    order = list(pool.uid); random.Random(SEED + 1).shuffle(order)   # one fixed order for all arms: first 256 usable -> max overlap across arms
    rows = pd.DataFrame([usable[u] for u in order if u in usable][:N_ROWS]); rows.insert(0, "rid", range(len(rows)))
    out = adir(a.arm) + "rows.parquet"; rows.to_parquet(out, index=False)
    done(out, dict(stage="rows", arm=a.arm, problems=len(pool), problems_with_row=len(usable), problems_without_row=no_row,
                   attempts_dropped=drop, rows=len(rows), first_right=round(float(rows.first_right.mean()), 4),
                   wrong_first_share=round(1 - float(rows.first_right.mean()), 4), attempt_used=rows.attempt.value_counts().sort_index().to_dict()))


def cmd_gen2(a):
    from mc.rollout import build_engine
    from vllm import SamplingParams
    rows = pd.read_parquet(adir(a.arm) + "rows.parquet"); out = adir(a.arm) + "gen2.jsonl"
    have = {r["rid"] for r in jl(out)}; todo = rows[~rows.rid.isin(have)].reset_index(drop=True)
    print(f"[a266-gen2] {a.arm}: {len(have)} done, {len(todo)} todo -> {out}", flush=True)
    if len(todo):   # build_engine sets max_model_len = max_tokens + 2048 -> 16,384 >= 9,000 + 7,168
        llm, tok = build_engine(model(a.arm), max_tokens=16384 - 2048, gpu_util=0.80, seed=2000)
        sp = SamplingParams(n=K2, temperature=1.0, top_p=1.0, top_k=-1, max_tokens=MAX2, stop_token_ids=STOP)
        outs = llm.generate(list(todo.prompt + todo.prefix), sp)   # raw completion: the model continues its own assistant text
        with open(out, "a") as fh:
            for (_, r), o in zip(todo.iterrows(), outs):
                fh.write(json.dumps({"rid": int(r.rid), "uid": r.uid, "texts": [c.text for c in o.outputs], "n_tok": [len(c.token_ids) for c in o.outputs],
                                     "finish": [c.finish_reason for c in o.outputs], "stop_reason": [c.stop_reason for c in o.outputs]}, ensure_ascii=False) + "\n")
    rs = jl(out); assert {r["rid"] for r in rs} == set(rows.rid), "gen2 incomplete"
    done(out, dict(stage="gen2", arm=a.arm, rows=len(rs)))


def summarize(rows, conts):
    from mc.grade import answer_part, boxed_answer, grade_answer, parse_options
    c = {r["rid"]: r for r in conts}; per = []
    for r in rows.itertuples():
        g = c[r.rid]; opt = parse_options(r.problem)
        right = [bool(grade_answer(boxed_answer(answer_part(r.prefix + t)) or "", r.gold, opt)) for t in g["texts"]]
        per.append(dict(fr=bool(r.first_right), right=right, tok=g["n_tok"], cap=[f == "length" for f in g["finish"]],
                        im_end=[s == 151645 for s in g.get("stop_reason", [])]))
    mixed = lambda ps: round(32 * float(np.mean([0 < sum(p["right"]) < len(p["right"]) for p in ps])), 2) if ps else None   # noqa: E731
    share = lambda ps, want: round(float(np.mean([x == want for p in ps for x in p["right"]])), 4) if ps else None   # noqa: E731
    wf, rf = [p for p in per if not p["fr"]], [p for p in per if p["fr"]]; tok = np.array([t for p in per for t in p["tok"]])
    return dict(rows=len(per), first_acc=round(len(rf) / len(per), 4), wrong_first_share=round(len(wf) / len(per), 4),
                tok_mean=round(float(tok.mean()), 1), tok_median=float(np.median(tok)), share_ge100=round(float((tok >= 100).mean()), 4),
                mixed_per32=mixed(per), mixed_per32_wrong_first=mixed(wf), mixed_per32_right_first=mixed(rf),
                fix_rate=share(wf, True), break_rate=share(rf, False), cap_share=round(float(np.mean([x for p in per for x in p["cap"]])), 4),
                im_end_stop_share=round(float(np.mean([x for p in per for x in p["im_end"]] or [0])), 4))


def cmd_summ(a):
    s = dict(arm=a.arm, model=MODELS[a.arm], variant=VARIANT[a.arm],
             **summarize(pd.read_parquet(adir(a.arm) + "rows.parquet"), jl(adir(a.arm) + "gen2.jsonl")))
    out = adir(a.arm) + "summary.json"; open(out, "w").write(json.dumps(s, indent=1))
    print(" ".join(f"{k}={v}" for k, v in s.items() if k not in ("model", "variant")), flush=True)


def cmd_verdict(a):
    s = {x: json.load(open(f)) for x in "ABCD" if os.path.exists(f := OUT + x + "/summary.json")}
    print("have:", " ".join(f"{x}: mixed/32={v['mixed_per32']} tok_mean={v['tok_mean']}" for x, v in s.items()))
    if "A" not in s:
        return print("verdict: A missing, nothing to judge")
    A = s["A"]
    if A["mixed_per32"] <= 3:
        print(f"WARNING: A mixed groups per 32 = {A['mixed_per32']} <= 3 -> tell the user before training (INTENT section 0)")
    main = A
    if "B" in s:
        B = s["B"]; ok = B["mixed_per32"] >= 0.7 * A["mixed_per32"] and B["tok_mean"] >= 0.5 * A["tok_mean"]
        print(f"prompt line B: {'PASS' if ok else 'FAIL'}  mixed {B['mixed_per32']} vs 0.7xA={0.7 * A['mixed_per32']:.2f}; tok_mean {B['tok_mean']} vs 0.5xA={0.5 * A['tok_mean']:.1f}")
        main = B if ok else A
    else:
        print("prompt line B: missing (main = A)")
    for x in "CD":
        if x in s:
            ok = s[x]["mixed_per32"] >= 0.6 * main["mixed_per32"]
            print(f"model line {x}: {'PASS' if ok else 'FAIL'}  mixed {s[x]['mixed_per32']} vs 0.6x{main['arm']}={0.6 * main['mixed_per32']:.2f}")
        else:
            print(f"model line {x}: missing")


def cmd_selftest(a):
    """CPU: rendering checks + summ/verdict on synthetic continuations (A rows, fake texts) under probe_1212/_selftest."""
    global OUT
    from transformers import AutoTokenizer
    from mc import context as ctx
    t4, t8, tb = (AutoTokenizer.from_pretrained(model(x)) for x in "ACD"); p = "What is $1+1$?"
    os.environ["PROMPT_VARIANT"] = "plain"; a_ref = t4.apply_chat_template(ctx.build_math_prompt(p, "plain"), tokenize=False, add_generation_prompt=True)
    assert render("A", t4, p) == a_ref, "A: turn1_prompt differs from the plain template render"
    os.environ["PROMPT_VARIANT"] = "base_boxed"; d_ref = ctx.turn1_prompt(tb, p, "base_boxed")   # a258 path (enable_thinking=True for base_boxed)
    assert render("D", tb, p) == d_ref and render("B", t4, p) == ctx.turn1_prompt(t4, p, "base_boxed"), "B/D differ from mc base_boxed render"
    c = render("C", t8, p); assert c.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"), c[-60:]
    for x, t in (("A", t4), ("B", t4), ("C", t8), ("D", tb)):
        print(f"[selftest] render {x}: {render(x, t, p)!r}")
    rows = pd.read_parquet(OUT + "A/rows.parquet").head(32); OUT = OUT + "_selftest/"
    rng = random.Random(0); fake = []
    for r in rows.itertuples():   # continuation = no new box (keeps first answer) | box gold | box wrong
        ts = [rng.choice(["\n\nWait, let me check. Yes.", f"\n\nWait. So \\boxed{{{r.gold}}}", "\n\nHmm, \\boxed{-12345}"]) for _ in range(K2)]
        fake.append({"rid": int(r.rid), "uid": r.uid, "texts": ts, "n_tok": [len(t4.encode(t)) for t in ts], "finish": ["stop"] * K2, "stop_reason": [None] * K2})
    for x in "ABCD":
        os.makedirs(OUT + x, exist_ok=True); rows.to_parquet(OUT + x + "/rows.parquet", index=False)
        with open(OUT + x + "/gen2.jsonl", "w") as fh:
            fh.writelines(json.dumps(f) + "\n" for f in (fake if x != "D" else [dict(f, texts=["\n\nDone."] * K2) for f in fake]))
        a.arm = x; cmd_summ(a)
    s = json.load(open(OUT + "D/summary.json"))
    assert s["mixed_per32"] == 0 and s["fix_rate"] == 0 and s["break_rate"] == 0, s   # D: no new box -> final = first answer
    cmd_verdict(a); print("[selftest] ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["pool", "gen1", "rows", "gen2", "summ", "verdict", "selftest"])
    ap.add_argument("--arm", choices=list("ABCD")); a = ap.parse_args()
    if a.cmd in ("gen1", "rows", "gen2", "summ") and not a.arm:
        sys.exit("--arm needed")
    globals()["cmd_" + a.cmd](a)
