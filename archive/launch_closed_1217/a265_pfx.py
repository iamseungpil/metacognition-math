"""a265 (12-12) D3: RLBT first-attempt rows for every problem of a problem list — ONE first attempt per problem (sample --sample), no weights, no filter.
Builder reused = the recipe's own: mc.pool --pfx_from (pfx_commit_records: cut at the token end of the first box with commit weight >= .5 that is not an
intermediate value), the same call a176_data.cut / a171_unify make. mc_pfx_hedge_route.parquet came from that cut (dapo_pfx_* -> a75 weights -> a109 long9000
-> a107 route -> a117 hedge). Then, as a202_data2820: keep prompt + prefix <= MAXP (9000) tokens, uniform fields (route_blind=True, p_succ=-1, src).
No sample_weight column: the run uses WKEY=uniform_none -> verl RandomSampler (no replacement, seed = data.seed).
--cut commit --box_scores B.. : exact recipe rule; B = box_scores.jsonl of the a265_box.sh parts (mc.shift_check --boxes --only_selected on <work>/u1.texts.jsonl, GPU).
--cut first                : CPU stand-in (every box commit weight 1 -> first box that is not an intermediate value). Used for the partial proof run.
usage: a265_pfx.py [--plist clean_dapo.parquet] [--gen gen_q4 gen_q4_rest] [--cut first|commit] [--box_scores B] [--partial] [--out mc_pfx_dapoall_u1.parquet]
--partial: problems without solutions are skipped and the output name gets .partial before .parquet. Run with the verl09 python, CPU only."""
import argparse, glob, hashlib, json, os, sys
sys.path.insert(0, "/home/ubuntu/seungpil/metacognition-math")
os.environ.setdefault("PROMPT_VARIANT", "plain")
import numpy as np
import pandas as pd
from transformers import AutoTokenizer
from mc import context as ctx
from mc import pool as mp
from mc.grade import boxed_spans
from mc.shift_check import BOX_CAP

D = "/hdd_data/seungpil/scratch/"; S = D + "data/std3200/"; MAXP = 9000
ab = lambda p, root: p if p.startswith("/") else root + p   # noqa: E731


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plist", default="clean_dapo.parquet"); ap.add_argument("--gen", nargs="*", default=["gen_q4", "gen_q4_rest"])
    ap.add_argument("--sample", type=int, default=0); ap.add_argument("--cut", choices=("first", "commit"), default="commit")
    ap.add_argument("--box_scores", nargs="*", default=[]); ap.add_argument("--partial", action="store_true")
    ap.add_argument("--out", default="mc_pfx_dapoall_u1.parquet"); ap.add_argument("--model", default=D + "models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--texts_only", action="store_true", help="write the work texts/pool files (input of the GPU box scoring) and stop")
    a = ap.parse_args()
    out = ab(a.out, D + "data/")
    if a.partial:
        out = out.removesuffix(".parquet") + ".partial.parquet"
    work = out.removesuffix(".parquet") + "_work/"; os.makedirs(work, exist_ok=True)
    pl = pd.read_parquet(ab(a.plist, S)).reset_index(drop=True)
    gen = {}
    for d in a.gen:
        for f in glob.glob(ab(d, S) + "/*.jsonl"):
            for x in open(f):
                if x.strip():
                    r = json.loads(x); gen[r["uid"]] = r
    miss = [u for u in pl.uid if u not in gen]
    if miss and not a.partial:
        sys.exit(f"[a265-pfx] {len(miss)} problems of the list have no solutions (use --partial or finish a265_gen)")
    have = pl[pl.uid.isin(gen)].reset_index(drop=True)
    # same separation as the recipe (mc.pool.build_pfx refuses overlap): drop problems of the commit-probe selection and of the val set
    probe = {str(r["uid"]) for r in json.load(open(D + "eval/probe_commit_selection.json"))}
    val = set(pd.read_parquet(D + "data/math_val_plain.parquet")["problem"].astype(str))
    sep = have.uid.isin(probe) | have.problem.isin(val)
    n_sep = int(sep.sum()); have = have[~sep].reset_index(drop=True)
    # pool parquet + texts.jsonl in mc.pool's own format (one rollout per problem, all selected)
    pool = pd.DataFrame([{"data_source": "dapo", "prompt": ctx.build_math_prompt(r.problem, "plain"), "problem": r.problem, "gold": str(r.gold),
                          "reward_model": {"style": "rule", "ground_truth": str(r.gold)},
                          "extra_info": {"problem": r.problem, "gold": str(r.gold), "level": "", "subject": "dapo", "prompt_variant": "plain", "forced_redirect": 0},
                          "state": "U1"} for r in have.itertuples()])
    tx = work + "u1.texts.jsonl"
    pool.to_parquet(work + "u1.parquet", index=False)
    with open(tx, "w") as fh:
        for i, r in enumerate(have.itertuples()):
            assert hashlib.md5(r.problem.encode()).hexdigest()[:12] == r.uid
            t = gen[r.uid]["texts"][a.sample]
            fh.write(json.dumps({"problem_idx": i, "uid": r.uid, "problem": r.problem, "gold": str(r.gold), "prompt_variant": "plain", "text": t,
                                 "final_answer": ctx.turn1_answer(t), "finish": gen[r.uid]["finish"][a.sample], "selected": True}, ensure_ascii=False) + "\n")
    if a.texts_only:
        return print(f"[a265-pfx] texts {len(have)} -> {tx} (score: mc.shift_check --boxes --only_selected --pool_texts {tx})")
    tok = AutoTokenizer.from_pretrained(a.model)
    if a.cut == "commit":
        a.box_scores or sys.exit("[a265-pfx] --cut commit needs --box_scores (a265_box.sh parts)")
        bs = work + "box_commit.jsonl"
        with open(bs, "w") as fh:   # parts of a265_box.sh: one row per uid, each part in texts order
            for f in a.box_scores:
                fh.writelines(x for x in open(f) if x.strip())
    else:   # every box (first BOX_CAP, as shift_check.box_requests) with commit weight 1; cut = token end of the closing brace (mc.pool._tok_end)
        bs = work + "box_first.jsonl"
        with open(bs, "w") as fh:
            for x in open(tx):
                r = json.loads(x); sp = boxed_spans(r["text"])[:BOX_CAP]
                if not sp:
                    continue
                offs = tok(r["text"], return_offsets_mapping=True, add_special_tokens=False)["offset_mapping"]
                cut = lambda e: next((y for q, y in offs if q < e <= y), e)   # noqa: E731
                fh.write(json.dumps({"uid": r["uid"], "problem_idx": r["problem_idx"], "gold": r["gold"], "selected": True, "row": r["problem_idx"],
                                     "boxes": [{"k": k, "cut": cut(e), "answer": a0, "w_ans": None, "commit_weight": 1.0} for k, (a0, _, e) in enumerate(sp)]}) + "\n")
    raw = work + "u1_cut.parquet"
    rc = mp.main(["--pfx_from", tx, "--commit_scores", bs, "--probe_selection", D + "eval/probe_commit_selection.json",
                  "--val", D + "data/math_val_plain.parquet", "--model_path", a.model, "--out", raw])
    assert rc == 0
    cs = json.loads(open(raw.removesuffix(".parquet") + ".summary.json").read())
    df = pd.read_parquet(raw)
    ext = [dict(e) for e in df["extra_info"]]
    n_tok = [len(tok.encode(ctx.turn1_prompt(tok, q, "plain") + e["prefix"], add_special_tokens=False)) for q, e in zip(df["problem"], ext)]
    p_tok = [len(tok.encode(e["prefix"], add_special_tokens=False)) for e in ext]
    keep = [i for i, n in enumerate(n_tok) if n <= MAXP]
    for i in keep:
        ext[i].update(weight=1.0, src="dapoall_u1", route_blind=True, p_succ=-1.0, sample=a.sample, cut_rule=a.cut)
    o = df.iloc[keep].copy(); o["extra_info"] = [ext[i] for i in keep]; o = o.reset_index(drop=True)
    o.to_parquet(out, index=False)
    fw = np.array([bool(ext[i]["first_wrong"]) for i in keep]); pt = np.array([p_tok[i] for i in keep])
    fin = {json.loads(x)["uid"]: json.loads(x)["finish"] for x in open(tx)}
    nobox = [u for u in fin if u not in {str(e["problem_uid"]) for e in ext}]
    summ = dict(plist=ab(a.plist, S), plist_problems=len(pl), no_solutions_yet=len(miss), dropped_probe_or_val=n_sep, with_solution=len(have), sample=a.sample, cut=a.cut,
                rows=len(o), first_wrong=int(fw.sum()), first_wrong_share=round(float(fw.mean()), 4),
                dropped=dict(no_box=cs["n_no_box"], no_committed_box=cs["n_no_committed_box"], too_long=len(df) - len(keep)),
                no_box_finish_length=sum(fin[u] == "length" for u in nobox),
                box_k_hist={str(k): int(sum(ext[i]["box_k"] == k for i in keep)) for k in sorted({ext[i]["box_k"] for i in keep})},
                prefix_tokens=dict(mean=round(float(pt.mean()), 1), p50=int(np.median(pt)), p90=int(np.percentile(pt, 90)), max=int(pt.max())),
                prompt_plus_prefix_max=int(max(n_tok[i] for i in keep)), maxp=MAXP, weights="none (use WKEY=uniform_none)", out=out)
    open(out.removesuffix(".parquet") + ".summary.json", "w").write(json.dumps(summ, indent=1))
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
