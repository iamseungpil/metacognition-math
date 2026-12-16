r"""a141 (10-31): Pair-SFT data (a84 `pair` recipe = a134_pair_shared_data.py) for another model/problem set.
Rows = --route parquet (the model's mc_pfx_commit_<TG>_screen_plain_long9000_route.parquet) restricted to the problem_uids of --uids_from
(the baselines' problem set); pool correct solutions = data/<TG>_pool_*.texts.jsonl (a84.pool_texts(TG)); tokenizer = --model.
Budget as a134: epochs over unique examples kept equal to a84 (3.51) -> steps = round(epochs*N/bs).
usage: a141_pair_data.py --tg dapo17 --model M --route R.parquet --uids_from data/q17_grpo_train.parquet --seed 301 --out X.jsonl"""
import argparse, contextlib, io, json, sys
from pathlib import Path
sys.path.insert(0, "/home/ubuntu/seungpil/metacognition-math"); sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import a84_sft_data as A

def main():
    ap = argparse.ArgumentParser()
    for k in ("--tg", "--model", "--route", "--uids_from", "--out"): ap.add_argument(k, required=True)
    ap.add_argument("--seed", type=int, default=301); ap.add_argument("--epochs", type=float, default=3.51); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--max_len", type=int, default=17408)
    a = ap.parse_args()
    keep = {str(dict(e)["problem_uid"]) for e in pd.read_parquet(a.uids_from)["extra_info"]}
    df = pd.read_parquet(a.route)
    def gated(tg):
        out = []
        for i, (q, e) in enumerate(zip(df["problem"], df["extra_info"])):
            e = dict(e)
            if str(e["problem_uid"]) not in keep: continue
            out.append({"pid": i, "problem": str(q), "gold": str(e.get("label") or e["gold"]), "pfx_id": str(e["pfx_id"]),
                        "uid": str(e["problem_uid"]), "prefix": str(e["prefix"]), "first_wrong": bool(e["first_wrong"])})
        return out
    A.gated = gated
    mk = lambda **k: argparse.Namespace(arm="pair", tg=a.tg, plus=False, smoke=False, gen_dir=None, model=a.model, bs=a.bs,
                                        max_len=a.max_len, seed=a.seed, **k)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): A.build(mk(steps=1, out=None))
    s1 = json.loads(buf.getvalue()); n = s1["unique_examples"]; steps = max(1, round(a.epochs * n / a.bs))
    print("[a141] unique pair examples", n, "hypotheses", s1["hypotheses"], "problems", s1["problems"], "missing chunks", s1["chunks_missing"], "-> steps", steps)
    A.build(mk(steps=steps, out=a.out))
if __name__ == "__main__": main()
