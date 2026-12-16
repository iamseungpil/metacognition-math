# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a150_gen.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""a150 step 3b: 4 base-model samples per pool problem (T 1.0, top-p 1, top-k -1, 12,288 tokens, PROMPT_VARIANT=plain), one shard.
usage: a150_gen.py --model M --tag q4 --shard i --nshard n   -> std3200/gen_<tag>/shard<i>of<n>.jsonl (appended per chunk, resumable)
Row: {uid, pidx, gold, texts[4], n_tok[4], finish[4]}. Grading is a separate CPU step (a150_build.py)."""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import argparse, json, os, sys
sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO))
os.environ.setdefault("PROMPT_VARIANT", "plain")
O = (_ROOT + "/scratch/data/std3200/")
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--tag", required=True)
ap.add_argument("--shard", type=int, required=True); ap.add_argument("--nshard", type=int, default=8)
ap.add_argument("--k", type=int, default=4); ap.add_argument("--chunk", type=int, default=400)
ap.add_argument("--max_tokens", type=int, default=12288); ap.add_argument("--gpu_util", type=float, default=0.80)
a = ap.parse_args()
import pandas as pd
from vllm import SamplingParams
from mc import context as ctx
from mc.rollout import build_engine
pool = pd.read_parquet(O + "pool6400.parquet")
pool = pool[pool.pidx % a.nshard == a.shard].reset_index(drop=True)
out = f"{O}gen_{a.tag}/shard{a.shard}of{a.nshard}.jsonl"; os.makedirs(os.path.dirname(out), exist_ok=True)
done = {json.loads(x)["uid"] for x in open(out)} if os.path.exists(out) else set()
todo = pool[~pool.uid.isin(done)].reset_index(drop=True)
print(f"[a150-gen] {a.tag} shard {a.shard}/{a.nshard}: {len(pool)} problems, {len(done)} done, {len(todo)} todo", flush=True)
if len(todo):
    llm, tok = build_engine(a.model, max_tokens=a.max_tokens, gpu_util=a.gpu_util, seed=1000 + a.shard)
    sp = SamplingParams(n=a.k, temperature=1.0, top_p=1.0, top_k=-1, max_tokens=a.max_tokens)
    for s in range(0, len(todo), a.chunk):
        ch = todo.iloc[s:s + a.chunk]
        outs = llm.generate([ctx.turn1_prompt(tok, p, "plain") for p in ch.problem], sp)
        with open(out, "a") as fh:
            for (_, r), o in zip(ch.iterrows(), outs):
                fh.write(json.dumps({"uid": r.uid, "pidx": int(r.pidx), "gold": r.gold, "texts": [c.text for c in o.outputs],
                                     "n_tok": [len(c.token_ids) for c in o.outputs], "finish": [c.finish_reason for c in o.outputs]}, ensure_ascii=False) + "\n")
        print(f"[a150-gen] chunk {s // a.chunk} written ({s + len(ch)}/{len(todo)})", flush=True)
print("[a150-gen] done", flush=True)
