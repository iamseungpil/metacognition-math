"""a266 (12-12) = a265_pfx.py for the "DAPO as it is" list and a prompt variant (--pv plain|base_boxed, required): every prompt, PROMPT_VARIANT,
the texts field and the output names use pv; outputs mc_pfx_dapoasis_<pv>.parquet (+ _work/); default --gen: plain -> gen_q4 gen_asis_plain,
base_boxed -> gen_asis_base_boxed. Rows whose text repeats an earlier row (dapo_asis keeps them) carry their own uid (md5 of text + #dup<k>).
a265 (12-12) D3: RLBT first-attempt rows for every problem of a problem list — ONE first attempt per problem (sample --sample), no weights, no filter.
Builder reused = the recipe's own: mc.pool --pfx_from (pfx_commit_records: cut at the token end of the first box with commit weight >= .5 that is not an
intermediate value), the same call a176_data.cut / a171_unify make. mc_pfx_hedge_route.parquet came from that cut (dapo_pfx_* -> a75 weights -> a109 long9000
-> a107 route -> a117 hedge). Then, as a202_data2820: keep prompt + prefix <= MAXP (9000) tokens, uniform fields (route_blind=True, p_succ=-1, src).
No sample_weight column: the run uses WKEY=uniform_none -> verl RandomSampler (no replacement, seed = data.seed).
--cut commit --box_scores B.. : exact recipe rule; B = box_scores.jsonl of the a265_box.sh parts (mc.shift_check --boxes --only_selected on <work>/u1.texts.jsonl, GPU).
--cut said                 : thinking runs, after the first answer stated inside the thinking block ("answer is N" or a box; said_spans).
--cut first                : CPU stand-in (every box commit weight 1 -> first box that is not an intermediate value). Used for the partial proof run.
usage: scripts/data/rlbt_rows.py --pv PV [--plist dapo_asis.parquet] [--gen DIR ..] [--cut first|commit] [--box_scores B] [--partial] [--out mc_pfx_dapoasis_<pv>.parquet]
       scripts/data/rlbt_rows.py --pv PV --subset_of ROWS.parquet --keep wrong|fixable|fixmix --out mc_pfx_dapoasis_<pv>_<keep>.parquet   (rows of a finished file, see subset())
--partial: problems without solutions are skipped and the output name gets .partial before .parquet. Run with the verl09 python, CPU only."""
import argparse, glob, hashlib, json, os, re, sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from scripts.exp.paths import P
PV = argparse.ArgumentParser(add_help=False)
PV.add_argument("--pv", required=True, choices=("plain", "base_boxed"))
PV = PV.parse_known_args()[0].pv
os.environ["PROMPT_VARIANT"] = PV   # mc.pool / mc.trainer read the variant from the environment
import numpy as np
import pandas as pd
from transformers import AutoTokenizer
from mc import context as ctx
from mc import pool as mp
from mc.grade import first_spans, think_part
from mc.shift_check import BOX_CAP

SAID = re.compile(r"(?i)\banswer\s+(?:is|would be|should be|must be)\s*:?\s*")


def said_spans(text):
    """--cut said (thinking runs): the first answer the model states inside the thinking block, as [(answer, start, end)] - "answer is N" or a box, whichever comes first.
    Suppositions ("if the answer is 23"), questions about the answer and statements without a number are skipped."""
    th = think_part(text); box = first_spans(text)[:1]
    for m in SAID.finditer(th, 0, box[0][1] if box else len(th)):
        before = re.split(r"[.\n?!]", th[max(0, m.start() - 80):m.start()])[-1]
        v = re.match(r"(?:\*\*|\$+|\\\(|\\\[)?\s*((?:\\[a-zA-Z]+(?:\{[^{}\n]*\})*|[-+*/^=(){}\[\]_√π%:]|\d[\d,]*(?:\.\d+)?|[a-zA-Z](?![a-zA-Z]))+)", th[m.end():m.end() + 80])
        if v and re.search(r"\d", v[1]) and not re.search(r"(?i)\b(if|suppose|assum\w*|whether|unless|say|not|maybe|perhaps)\b", before):
            val = v[1].rstrip(",.:=([{"); ans = val.split("=")[-1]
            return [(ans.strip("[]") if ans.count("[") != ans.count("]") else ans, m.start(), m.end() + v.start(1) + len(val))]
    return box


D = P["work"] + "/"; S = D + "data/std3200/"; MAXP = 9000
ab = lambda p, root: p if p.startswith("/") else root + p   # noqa: E731


def subset(a, out):
    """--subset_of FILE --keep K: rows of a finished file (no solutions needed). wrong = first attempt wrong; fixable = wrong and the base model solved
    the problem in another sample (--refs holds a solution for it, not the answer only); fixmix = fixable + as many right-first rows (seed 0)."""
    df = pd.read_parquet(ab(a.subset_of, D + "data/")); refs = json.load(open(ab(a.refs, D + "data/")))
    fw = np.array([bool(e["first_wrong"]) for e in df["extra_info"]]); key = [p[-1]["content"] for p in df["prompt"]]
    assert sum(k in refs for k in key) > .99 * len(df), "the prompt texts do not match the --refs keys"
    sol = np.array([not refs.get(k, "The correct answer is").startswith("The correct answer is") for k in key])
    keep = fw if a.keep == "wrong" else fw & sol
    if a.keep == "fixmix":
        keep = keep | np.isin(np.arange(len(df)), np.random.default_rng(0).choice(np.flatnonzero(~fw), int(keep.sum()), replace=False))
    df[keep].reset_index(drop=True).to_parquet(out, index=False)
    summ = dict(subset_of=a.subset_of, keep=a.keep, rows=int(keep.sum()), of=len(df), first_wrong=int((fw & keep).sum()), first_wrong_share=round(float(fw[keep].mean()), 4),
                wrong_with_solution_in_source=int((fw & sol).sum()), wrong_in_source=int(fw.sum()), out=out)
    open(out.removesuffix(".parquet") + ".summary.json", "w").write(json.dumps(summ, indent=1)); print(json.dumps(summ))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pv", required=True, choices=("plain", "base_boxed"))
    ap.add_argument("--plist", default="dapo_asis.parquet"); ap.add_argument("--gen", nargs="*", default=None)
    ap.add_argument("--sample", type=int, default=0); ap.add_argument("--cut", choices=("first", "commit", "said"), default="commit")
    ap.add_argument("--append", default="", help="text put after every first attempt, e.g. $'\\n\\nWait,' for models that stop at their first answer (the teacher never sees it)")
    ap.add_argument("--box_scores", nargs="*", default=[]); ap.add_argument("--partial", action="store_true")
    ap.add_argument("--keep_all", action="store_true")   # 12-12 user: use every problem -> --cut first, no box looks final -> cut at the LAST box; with --maxp 14400 no row is too long
    ap.add_argument("--maxp", type=int, default=MAXP)
    ap.add_argument("--out", default=f"mc_pfx_dapoasis_{PV}.parquet"); ap.add_argument("--model", default=D + "models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--texts_only", action="store_true", help="write the work texts/pool files (input of the GPU box scoring) and stop")
    ap.add_argument("--subset_of", default="", help="a finished rows file: write only its rows chosen by --keep to --out"); ap.add_argument("--keep", choices=("wrong", "fixable", "fixmix"), default="fixable")
    ap.add_argument("--refs", default="opsd_refs_dapoasis_base_boxed.json")
    a = ap.parse_args()
    a.gen = a.gen if a.gen is not None else (["gen_q4", "gen_asis_plain"] if PV == "plain" else ["gen_asis_base_boxed"])
    for d in a.gen:
        assert d.rstrip("/").endswith("_" + PV) or (PV == "plain" and d.rstrip("/").split("/")[-1] == "gen_q4"), f"--gen {d} is not a {PV} solution dir"
    assert PV in a.out, f"--out must carry the variant name {PV}: {a.out}"
    out = ab(a.out, D + "data/")
    if a.subset_of:
        return subset(a, out)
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
        sys.exit(f"[a266-pfx] {len(miss)} problems of the list have no solutions (use --partial or finish a266_gen)")
    have = pl[pl.uid.isin(gen)].reset_index(drop=True)
    # same separation as the recipe (mc.pool.build_pfx refuses overlap): drop problems of the commit-probe selection and of the val set
    probe = {str(r["uid"]) for r in json.load(open(D + "eval/probe_commit_selection.json"))}
    val = set(pd.read_parquet(D + "data/math_val_plain.parquet")["problem"].astype(str))
    sep = have.uid.isin(probe) | have.problem.isin(val) | have.problem.isin(set(pl.problem[pl.uid.isin(probe)]))   # a266: + repeated texts of probe problems
    n_sep = int(sep.sum()); have = have[~sep].reset_index(drop=True)
    # pool parquet + texts.jsonl in mc.pool's own format (one rollout per problem, all selected)
    pool = pd.DataFrame([{"data_source": "dapo", "prompt": ctx.build_math_prompt(r.problem, PV), "problem": r.problem, "gold": str(r.gold),
                          "reward_model": {"style": "rule", "ground_truth": str(r.gold)},
                          "extra_info": {"problem": r.problem, "gold": str(r.gold), "level": "", "subject": "dapo", "prompt_variant": PV, "forced_redirect": 0},
                          "state": "U1"} for r in have.itertuples()])
    dup = set(pl.uid[pl.problem.duplicated()])   # later rows with the same text (own uid)
    tx = work + "u1.texts.jsonl"
    pool.to_parquet(work + "u1.parquet", index=False)
    with open(tx, "w") as fh:
        for i, r in enumerate(have.itertuples()):
            assert hashlib.md5(r.problem.encode()).hexdigest()[:12] == r.uid or r.uid in dup, r.uid
            t = gen[r.uid]["texts"][a.sample]
            fh.write(json.dumps({"problem_idx": i, "uid": r.uid, "problem": r.problem, "gold": str(r.gold), "prompt_variant": PV, "text": t,
                                 "final_answer": ctx.turn1_answer(t), "finish": gen[r.uid]["finish"][a.sample], "selected": True}, ensure_ascii=False) + "\n")
    if a.texts_only:
        return print(f"[a266-pfx] pv={PV} texts {len(have)} -> {tx} (score: mc.shift_check --boxes --only_selected --pool_texts {tx})")
    tok = AutoTokenizer.from_pretrained(a.model)
    spans = said_spans if a.cut == "said" else first_spans
    if a.cut == "commit":
        a.box_scores or sys.exit("[a266-pfx] --cut commit needs --box_scores (a266_box.sh parts)")
        bs = work + "box_commit.jsonl"
        with open(bs, "w") as fh:   # parts of a266_box.sh: one row per uid, each part in texts order
            for f in a.box_scores:
                fh.writelines(x for x in open(f) if x.strip())
    else:   # every box (first BOX_CAP, as shift_check.box_requests) with commit weight 1; cut = token end of the closing brace (mc.pool._tok_end)
        bs = work + "box_first.jsonl"
        from mc.probe import intermediate_box; n_fb = 0
        with open(bs, "w") as fh:
            for x in open(tx):
                r = json.loads(x); sp = spans(r["text"])[:BOX_CAP]
                if not sp:
                    continue
                offs = tok(r["text"], return_offsets_mapping=True, add_special_tokens=False)["offset_mapping"]
                pick = None if not a.keep_all else next((k for k, (_, b0, e0) in enumerate(sp) if not intermediate_box(r["text"], b0, e0)), len(sp) - 1)
                n_fb += bool(a.keep_all and all(intermediate_box(r["text"], b0, e0) for _, b0, e0 in sp))
                cut = lambda e: next((y for q, y in offs if q < e <= y), e)   # noqa: E731
                fh.write(json.dumps({"uid": r["uid"], "problem_idx": r["problem_idx"], "gold": r["gold"], "selected": True, "row": r["problem_idx"],
                                     "boxes": [{"k": k, "cut": cut(e), "answer": a0, "w_ans": None, "commit_weight": 1.0 if pick is None or k == pick else 0.0} for k, (a0, _, e) in enumerate(sp)]}) + "\n")
    raw = work + "u1_cut.parquet"; mp.first_spans = spans   # the record builder cuts at the same spans
    rc = mp.main(["--pfx_from", tx, "--commit_scores", bs, "--probe_selection", D + "eval/probe_commit_selection.json",
                  "--val", D + "data/math_val_plain.parquet", "--model_path", a.model, "--out", raw] + (["--no_veto"] if a.keep_all else []))
    assert rc == 0
    cs = json.loads(open(raw.removesuffix(".parquet") + ".summary.json").read())
    df = pd.read_parquet(raw)
    ext = [dict(e, prefix=e["prefix"] + a.append) for e in df["extra_info"]]
    n_tok = [len(tok.encode(ctx.turn1_prompt(tok, q, PV) + ctx.open_think(e["prefix"]), add_special_tokens=False)) for q, e in zip(df["problem"], ext)]
    p_tok = [len(tok.encode(e["prefix"], add_special_tokens=False)) for e in ext]
    keep = [i for i, n in enumerate(n_tok) if n <= a.maxp]
    for i in keep:
        ext[i].update(weight=1.0, src=f"dapoasis_{PV}", route_blind=True, p_succ=-1.0, sample=a.sample, cut_rule=a.cut + ("+append" if a.append else ""))
    o = df.iloc[keep].copy(); o["extra_info"] = [ext[i] for i in keep]; o = o.reset_index(drop=True)
    # a266: mc.pool joins pool rows by problem text; rows that repeat a text (5 such texts carry two golds) take gold from their own record
    o["gold"] = [str(e["gold"]) for e in o["extra_info"]]; o["reward_model"] = [{"style": "rule", "ground_truth": g} for g in o["gold"]]
    o.to_parquet(out, index=False)
    fw = np.array([bool(ext[i]["first_wrong"]) for i in keep]); pt = np.array([p_tok[i] for i in keep])
    fin = {json.loads(x)["uid"]: json.loads(x)["finish"] for x in open(tx)}
    nobox = [u for u in fin if u not in {str(e["problem_uid"]) for e in ext}]
    summ = dict(pv=PV, plist=ab(a.plist, S), plist_problems=len(pl), no_solutions_yet=len(miss), dropped_probe_or_val=n_sep, with_solution=len(have), sample=a.sample, cut=a.cut,
                rows=len(o), first_wrong=int(fw.sum()), first_wrong_share=round(float(fw.mean()), 4),
                dropped=dict(no_box=cs["n_no_box"], no_committed_box=cs["n_no_committed_box"], too_long=len(df) - len(keep)),
                no_box_finish_length=sum(fin[u] == "length" for u in nobox),
                box_k_hist={str(k): int(sum(ext[i]["box_k"] == k for i in keep)) for k in sorted({ext[i]["box_k"] for i in keep})},
                prefix_tokens=dict(mean=round(float(pt.mean()), 1), p50=int(np.median(pt)), p90=int(np.percentile(pt, 90)), max=int(pt.max())),
                prompt_plus_prefix_max=int(max(n_tok[i] for i in keep)), maxp=a.maxp, keep_all=bool(a.keep_all), cut_at_last_box=(n_fb if a.cut == "first" else 0), weights="none (use WKEY=uniform_none)", out=out)
    open(out.removesuffix(".parquet") + ".summary.json", "w").write(json.dumps(summ, indent=1))
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
