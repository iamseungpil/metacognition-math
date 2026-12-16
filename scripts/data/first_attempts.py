"""a266 (12-12) = a265_gen.py with the prompt variant as a parameter (--pv); sampling unchanged:
k=4, T 1.0, top-p 1, top-k -1, max_tokens 12,288, engine seed 1000 + shard, chunks of 400, resumable. The prompt = mc.context.turn1_prompt(tok, problem, pv)
with PROMPT_VARIANT=pv in the environment (base_boxed: one user turn, no system turn; render passes enable_thinking=True, which the
Qwen3-4B-Instruct-2507 template ignores).
usage: scripts/data/first_attempts.py --pv plain|base_boxed --model M --shard i --nshard n [--pool pool_asis_<pv>.parquet] [--out_dir gen_asis_<pv>] [--check]
  (relative paths are under data/std3200/) -> <out_dir>/shard<i>of<n>.jsonl, rows {uid, pidx, gold, texts[4], n_tok[4], finish[4]} (= gen_q4 rows);
  <out_dir>/PV holds the variant; a run with another variant into the same dir stops.
  --check: read the pool, print the shard plan and one rendered prompt length, no model and no GPU."""
import argparse, json, os, sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from scripts.exp.paths import P
O = P["data"] + "/std3200/"
ab = lambda p: p if p.startswith("/") else O + p   # noqa: E731
ap = argparse.ArgumentParser()
ap.add_argument("--pv", required=True, choices=("plain", "base_boxed"))
ap.add_argument("--model", required=True); ap.add_argument("--pool", default=""); ap.add_argument("--out_dir", default="")
ap.add_argument("--shard", type=int, required=True); ap.add_argument("--nshard", type=int, default=8)
ap.add_argument("--k", type=int, default=4); ap.add_argument("--chunk", type=int, default=400)
ap.add_argument("--max_tokens", type=int, default=12288); ap.add_argument("--gpu_util", type=float, default=0.80)
ap.add_argument("--check", action="store_true")
ap.add_argument("--nothink", action="store_true")   # 12-12: Qwen3-8B / 1.7B with enable_thinking=False (= a266_probe arm C render; public *_nothink scripts)
a = ap.parse_args()
os.environ["PROMPT_VARIANT"] = a.pv
pool_f, out_dir = ab(a.pool or f"pool_asis_{a.pv}.parquet"), ab(a.out_dir or f"gen_asis_{a.pv}")
assert out_dir.rstrip("/").endswith("_" + a.pv), f"--out_dir must end in _{a.pv}: {out_dir}"
import pandas as pd
from mc import context as ctx
from mc.rollout import build_engine
pool = pd.read_parquet(pool_f)
pool = pool[pool.pidx % a.nshard == a.shard].reset_index(drop=True)
out = f"{out_dir}/shard{a.shard}of{a.nshard}.jsonl"
done = {json.loads(x)["uid"] for x in open(out)} if os.path.exists(out) else set()
todo = pool[~pool.uid.isin(done)].reset_index(drop=True)
rend = lambda p: (tok.apply_chat_template(ctx.build_math_prompt(p, a.pv), tokenize=False, add_generation_prompt=True, enable_thinking=False) if a.nothink else ctx.turn1_prompt(tok, p, a.pv))   # noqa: E731
pvf = f"{out_dir}/PV"
if os.path.exists(pvf) and open(pvf).read().strip() != a.pv:
    sys.exit(f"[a266-gen] {out_dir} holds {open(pvf).read().strip()} solutions, not {a.pv}")
print(f"[a266-gen] pv={a.pv} shard {a.shard}/{a.nshard}: {len(pool)} problems, {len(done)} done, {len(todo)} todo -> {out}", flush=True)
if a.check:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    p0 = rend(pool.problem[0]) if len(pool) else ""
    print(f"[a266-gen] check ok: build_engine={build_engine.__name__} variant={ctx.default_variant()} prompt0_tokens={len(tok.encode(p0))}", flush=True)
    print(f"[a266-gen] prompt0 = {p0!r}"[:400], flush=True)
    sys.exit(0)
os.makedirs(out_dir, exist_ok=True)
open(pvf, "w").write(a.pv + "\n")
if len(todo):
    from vllm import SamplingParams
    llm, tok = build_engine(a.model, max_tokens=a.max_tokens, gpu_util=a.gpu_util, seed=1000 + a.shard)
    sp = SamplingParams(n=a.k, temperature=1.0, top_p=1.0, top_k=-1, max_tokens=a.max_tokens)
    for s in range(0, len(todo), a.chunk):
        ch = todo.iloc[s:s + a.chunk]
        outs = llm.generate([rend(p) for p in ch.problem], sp)
        with open(out, "a") as fh:
            for (_, r), o in zip(ch.iterrows(), outs):
                fh.write(json.dumps({"uid": r.uid, "pidx": int(r.pidx), "gold": r.gold, "texts": [c.text for c in o.outputs],
                                     "n_tok": [len(c.token_ids) for c in o.outputs], "finish": [c.finish_reason for c in o.outputs]}, ensure_ascii=False) + "\n")
        print(f"[a266-gen] chunk {s // a.chunk} written ({s + len(ch)}/{len(todo)})", flush=True)
print("[a266-gen] done", flush=True)
