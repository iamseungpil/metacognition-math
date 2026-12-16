# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a150_build.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""a150 steps 3c-4 (prereg 수정 100): grade the 4 base samples, filter 1-3 correct of 4, draw 3,200, write the train parquets + Pair-SFT pairs.
usage: a150_build.py --tag q4 --model /hdd_data/seungpil/scratch/models/Qwen3-4B-Instruct-2507 [--nshard 8]
Inputs : std3200/pool6400.parquet, std3200/gen_<tag>/shard*of<n>.jsonl
Outputs: std3200/std_<tag>_gen4.jsonl (all graded samples) · std3200_<tag>_ids.json · std_<tag>_rl.parquet · std_<tag>_B.parquet ·
         std_<tag>_sft_pairs.jsonl (+ .summary.json) · std_<tag>_summary.json
Grading rule (both stacks, audit M4): correct = grade_answer(last \\boxed{} of the text, gold); no box = wrong.
B prefix = sample #1 up to the end of its first \\boxed{...} (mc.pool.first_box_cut = mc.grade.boxed_spans, pushed to the token end)."""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import argparse, glob, hashlib, json, os, random, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO)); sys.path.insert(0, os.environ.get("RLBT_SETUP_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../s4_setup/data")))
O = (_ROOT + "/scratch/data/std3200/")
SEED = 20261031
N_OUT, EPOCHS, BS, MAX_LEN = 3200, 3.51, 64, 17408     # epochs/bs/max_len = a134/a141 Pair-SFT recipe (a84 epochs-matched)


def grade_row(args):
    from mc.grade import boxed_answer, grade_answer
    gold, texts = args
    return [bool(boxed_answer(t) and grade_answer(boxed_answer(t), gold)) for t in texts]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--model", required=True); ap.add_argument("--nshard", type=int, default=8); ap.add_argument("--partial", action="store_true", help="test run on the shards written so far (outputs get tag <tag>_partial)")
    a = ap.parse_args()
    import pandas as pd
    from transformers import AutoTokenizer
    from mc import context as ctx
    from mc.grade import boxed_spans, grade_answer
    from mc.pool import first_box_cut
    import a84_sft_data as A
    S: dict = {}
    pool = pd.read_parquet(O + "pool6400.parquet")
    for f in sorted(glob.glob(f"{O}gen_{a.tag}/shard*of{a.nshard}.jsonl")):
        for x in open(f):
            r = json.loads(x); S[r["uid"]] = r
    miss = set(pool.uid) - set(S)
    if a.partial:
        pool, a.tag = pool[pool.uid.isin(S)].reset_index(drop=True), a.tag + "_partial"
    else:
        assert not miss, f"{len(miss)} pool problems without samples"
    rows = [S[u] for u in pool.uid]
    problem = dict(zip(pool.uid, pool.problem))
    with ProcessPoolExecutor(48) as ex:
        cor = list(ex.map(grade_row, [(r["gold"], r["texts"]) for r in rows], chunksize=16))
    with open(f"{O}std_{a.tag}_gen4.jsonl", "w") as fh:
        for r, c in zip(rows, cor):
            fh.write(json.dumps({**r, "correct": c}, ensure_ascii=False) + "\n")
    nc = Counter(sum(c) for c in cor)
    ntok = [t for r in rows for t in r["n_tok"]]; fin = Counter(f for r in rows for f in r["finish"])
    summ = {"model": a.model, "pool": len(rows), "n_correct_hist": {str(k): nc[k] for k in range(5)}, "samples": len(ntok),
            "mean_tokens": round(sum(ntok) / len(ntok), 1), "finish": dict(fin), "sample_acc": round(sum(map(sum, cor)) / len(ntok), 4),
            "no_box_samples": sum(1 for r in rows for t in r["texts"] if not boxed_spans(t))}
    kept = [i for i, c in enumerate(cor) if 1 <= sum(c) <= 3]
    summ["kept_1to3_of_4"] = len(kept)
    sel = random.Random(SEED).sample(kept, min(N_OUT, len(kept)))      # random order = the one pre-shuffle
    summ["selected"] = len(sel); summ["selected_lt_3200"] = len(sel) < N_OUT
    ids = [rows[i]["uid"] for i in sel]
    json.dump({"model": a.model, "seed": SEED, "n": len(ids), "pool_sha256_sorted_uids": hashlib.sha256("\n".join(sorted(pool.uid)).encode()).hexdigest(),
               "sha256_sorted_ids": hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest(), "ids": ids},
              open(f"{O}std3200_{a.tag}_ids.json", "w"))
    tok = AutoTokenizer.from_pretrained(a.model)
    enc = lambda s: tok.encode(s, add_special_tokens=False)     # noqa: E731
    rl, bb, pairs_src = [], [], []
    st = Counter(); plen, mism = [], 0
    for j, i in enumerate(sel):
        r = rows[i]; u, gold, prob = r["uid"], r["gold"], problem[r["uid"]]
        t1 = r["texts"][0]; cut = first_box_cut(t1, tok)
        pre, fa = (t1[:cut], boxed_spans(t1)[0][0]) if cut is not None else ("", "")
        fw = bool(pre) and not grade_answer(fa, gold)
        st["no_box" if not pre else ("first_wrong" if fw else "first_right")] += 1
        base = {"index": j, "split": "train", "problem": prob, "gold": gold, "label": gold, "problem_uid": u, "problem_idx": j,
                "level": "", "subject": "dapo", "prompt_variant": "plain", "forced_redirect": 0}
        common = {"data_source": "math_dapo", "prompt": ctx.build_math_prompt(prob, "plain"), "ability": "MATH", "problem": prob, "gold": gold,
                  "reward_model": {"style": "rule", "ground_truth": gold}}
        rl.append({**common, "extra_info": {**base, "pfx_id": f"{u}:0:none", "prefix": "", "first_answer": "", "first_wrong": False}})
        bb.append({**common, "extra_info": {**base, "pfx_id": f"{u}:0:{0 if pre else 'none'}", "prefix": pre, "first_answer": fa, "first_wrong": fw,
                                            "attempt_seed_idx": 0, "has_prefix": bool(pre)}})
        if pre:
            head = enc(ctx.turn1_prompt(tok, prob, "plain"))
            mism += head + enc(pre) != enc(ctx.turn1_prompt(tok, prob, "plain") + pre)
            plen.append(len(head) + len(enc(pre)))
        if fw:      # Pair-SFT hypotheses: wrong first box of sample #1, correct independent samples 2-4 (complete, not truncated)
            cands = [r["texts"][k] for k in (1, 2, 3) if cor[i][k] and r["finish"][k] == "stop"]
            st["pair_hyp_with_cand"] += bool(cands); st["pair_hyp_without_cand"] += not cands
            if cands:
                close, own = A.own_closing(pre, t1)
                pairs_src += [{"hyp": f"{u}:0:0", "kind": "pair_i2c", "uid": u, "pfx_id": f"{u}:0:0", "problem": prob, "prefix": pre,
                               "target": A.pair_target(close, y2)} for y2 in cands]
    for nm, d in (("rl", rl), ("B", bb)):
        pd.DataFrame(d).to_parquet(f"{O}std_{a.tag}_{nm}.parquet", index=False)
    srt = sorted(plen)
    summ.update(first_attempt={"right": st["first_right"], "wrong": st["first_wrong"], "no_box_rows(plain GRPO)": st["no_box"]},
                prefix_prompt_tokens={"n": len(plen), "mean": round(sum(plen) / max(1, len(plen))), "p99": srt[int(.99 * (len(srt) - 1))] if srt else 0,
                                      "max": srt[-1] if srt else 0, "prefix_token_split_mismatch": int(mism)})
    pl_max = max(len(enc(ctx.turn1_prompt(tok, r["extra_info"]["problem"], "plain"))) for r in rl)
    summ["public_prompt_tokens_max(no prefix)"] = pl_max
    # Pair-SFT: a84 recipe (loss on target only), epochs-matched steps
    e = A.Enc(a.model)
    for x in pairs_src:
        x["n_ctx"], x["n_tgt"] = len(e.context(x["problem"], x["prefix"])), len(e.target(x["target"]))
    keep = [x for x in pairs_src if x["n_ctx"] + x["n_tgt"] <= MAX_LEN]
    n_u = len(keep); steps = max(1, round(EPOCHS * n_u / BS)) if n_u else 0
    seq = A.draw(keep, steps * BS, 301, per_hyp=True) if n_u else []
    with open(f"{O}std_{a.tag}_sft_pairs.jsonl", "w") as fh:
        fh.writelines(json.dumps({k: x[k] for k in ("kind", "uid", "pfx_id", "problem", "prefix", "target", "n_ctx", "n_tgt")}, ensure_ascii=False) + "\n" for x in seq)
    summ["pair_sft"] = {"hypotheses(wrong first box & >=1 correct 2-4)": st["pair_hyp_with_cand"], "wrong_first_without_correct_other": st["pair_hyp_without_cand"],
                        "unique_pairs": len(pairs_src), "dropped_too_long(>%d tok)" % MAX_LEN: len(pairs_src) - n_u, "unique_pairs_used": n_u,
                        "epochs": EPOCHS, "bs": BS, "steps": steps, "sequences_drawn": len(seq),
                        "rl_matched_reference_updates(100 steps x 2)": 200, "max_len": MAX_LEN, "draw_seed": 301}
    json.dump(summ, open(f"{O}std_{a.tag}_summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
