"""a265 (12-12) D2: = /hdd_data/seungpil/scratch/analysis/u_checks_0925/a150_gen.py with the pool file and output dir as parameters.
Sampling unchanged: k=4, T 1.0, top-p 1, top-k -1, max_tokens 12,288, PROMPT_VARIANT=plain, engine seed 1000 + shard, chunks of 400, resumable.
usage: a265_gen.py --model M --pool pool_rest_q4.parquet --out_dir gen_q4_rest --shard i --nshard n [--check]
  (relative paths are under data/std3200/) -> <out_dir>/shard<i>of<n>.jsonl, rows {uid, pidx, gold, texts[4], n_tok[4], finish[4]} (= gen_q4 rows).
  --check: read the pool, print the shard plan and import mc.context / mc.rollout.build_engine, no model and no GPU."""
import argparse, json, os, sys
sys.path.insert(0, "/home/ubuntu/seungpil/metacognition-math")
os.environ.setdefault("PROMPT_VARIANT", "plain")
O = "/hdd_data/seungpil/scratch/data/std3200/"
ab = lambda p: p if p.startswith("/") else O + p   # noqa: E731
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--pool", required=True); ap.add_argument("--out_dir", required=True)
ap.add_argument("--shard", type=int, required=True); ap.add_argument("--nshard", type=int, default=8)
ap.add_argument("--k", type=int, default=4); ap.add_argument("--chunk", type=int, default=400)
ap.add_argument("--max_tokens", type=int, default=12288); ap.add_argument("--gpu_util", type=float, default=0.80)
ap.add_argument("--check", action="store_true")
a = ap.parse_args()
import pandas as pd
from mc import context as ctx
from mc.rollout import build_engine
pool = pd.read_parquet(ab(a.pool))
pool = pool[pool.pidx % a.nshard == a.shard].reset_index(drop=True)
out = f"{ab(a.out_dir)}/shard{a.shard}of{a.nshard}.jsonl"
done = {json.loads(x)["uid"] for x in open(out)} if os.path.exists(out) else set()
todo = pool[~pool.uid.isin(done)].reset_index(drop=True)
print(f"[a265-gen] shard {a.shard}/{a.nshard}: {len(pool)} problems, {len(done)} done, {len(todo)} todo -> {out}", flush=True)
if a.check:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    p0 = ctx.turn1_prompt(tok, pool.problem[0], "plain") if len(pool) else ""
    print(f"[a265-gen] check ok: build_engine={build_engine.__name__} variant={ctx.default_variant()} prompt0_tokens={len(tok.encode(p0))}", flush=True)
    sys.exit(0)
os.makedirs(os.path.dirname(out), exist_ok=True)
if len(todo):
    from vllm import SamplingParams
    llm, tok = build_engine(a.model, max_tokens=a.max_tokens, gpu_util=a.gpu_util, seed=1000 + a.shard)
    sp = SamplingParams(n=a.k, temperature=1.0, top_p=1.0, top_k=-1, max_tokens=a.max_tokens)
    for s in range(0, len(todo), a.chunk):
        ch = todo.iloc[s:s + a.chunk]
        outs = llm.generate([ctx.turn1_prompt(tok, p, "plain") for p in ch.problem], sp)
        with open(out, "a") as fh:
            for (_, r), o in zip(ch.iterrows(), outs):
                fh.write(json.dumps({"uid": r.uid, "pidx": int(r.pidx), "gold": r.gold, "texts": [c.text for c in o.outputs],
                                     "n_tok": [len(c.token_ids) for c in o.outputs], "finish": [c.finish_reason for c in o.outputs]}, ensure_ascii=False) + "\n")
        print(f"[a265-gen] chunk {s // a.chunk} written ({s + len(ch)}/{len(todo)})", flush=True)
print("[a265-gen] done", flush=True)
