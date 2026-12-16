# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a197_flops_exact.py (2026-11-09); only path lines differ (tests/check_copies.py).
r"""a197 (11-08): training compute per step, counted from the logged token counts of THAT step -> paper/figures/data_1105/flops_exact.json
Runs, log stitching, accuracy source = a180_flops.py (same seed-3 runs as flops.json).  Run with /hdd_data/seungpil/envs/verl09/bin/python.
Architecture: Qwen3-4B-Instruct-2507 config.json (36 layers, hidden 2560, intermediate 9728, 32 heads x head_dim 128, 8 kv heads, vocab 151936).
DENSE (matmul) FLOPs per token, forward = 2 * params:
  per layer  attn linear: hidden*(q 4096 + k 1024 + v 1024) + o 4096*hidden = 2560*10240 ; MLP 3*hidden*inter = 3*2560*9728
  N_exact = 36 * (26.21M + 74.65M) + lm_head V*hidden (389M; the tied input embedding is a lookup, no FLOPs) = 4.0203e9   -> 'cum_flops'
  N_verl  = same + embedding counted a second time (2*V*hidden) = 4.409e9: ONLY used to compare with verl's MFU (that is verl's counter).
ATTENTION (QK^T and AV), d_attn = 32*128 = 4096, L = 36.  The installed verl (envs/verl09 verl/utils/flops_counter.py, _estimate_qwen2_flops, also used for qwen3)
  counts attention as 6 * L * d_attn * sum(s^2) for fwd+bwd = causal half (one forward = 2*L*d_attn*s^2); it is NOT the 12*... full-square formula.
  'cum_flops_attn'        = dense + causal attention (verl's convention) with s = P + R of the step (mean lengths, rows * s^2); generation exact causal:
                            prefill n_prompts*P^2/2 (shared over the 8 samples = prefix caching) + decode rows*(P*R + R^2/2).
  'cum_flops_attn_fullsq' = dense + non-causal full-square attention (4*L*d_attn*s^2 per forward, 12*... for fwd+bwd) in every pass (what a plain 12*L*H*s^2 gives).
Per step passes (all from the step's own logged P=prompt_length/mean, R=response_length/mean, tot=perf/total_num_tokens, rows=tot/(P+R), prompts=rows/8):
  generation  2N*(prompts*P + rows*R)  [prefill once per prompt (prefix cache) + decode]       + attention(gen)
  old_log_prob 2N*tot  (fwd)       actor update 6N*tot (fwd+bwd; activation re-computation NOT counted, as verl)      + attention x1 / x3
  teacher fwd 2N*teacher_tokens (+ attention x1 over teacher sequences):
    RLBT : [MC][OPSD] rows (blind-scored rows) and tokens (= scored window tokens, logged). The teacher tree is head + y[0:n_tok] (train_hook.blind_scores),
           so teacher tokens = tokens + rows*(HEAD + DS_FRONT 16) (tail after the window not logged -> ignored, small); HEAD = 191.1 = mean over the 1,190
           training rows of tokens(chat prompt + FACT_TMPL(first answer)), measured with the tokenizer (a180 used 160.4 = no template text).
    RLRT / SDPO : rows*reprompt_sample_fraction sequences of P + demo + 30 + R   (demo = one correct own solution, ESTIMATE = R; 30 = template, ESTIMATE; not logged)
    RLSD : rows*samples_with_ground_truth sequences of P + 30 + R (gold answer in context; 30 ESTIMATE)
  verl's separate ref pass (timing_s/ref present in the mc-stack logs, KL_COEF=0 so it is not needed) is NOT in any cum_flops: reported in parts.ref_pass_unneeded.
Preparation (one-off, step 0, 'prep', NOT in cum_*; 'incl_prep' fields add it; applies to RLBT, GRPO first-attempt, Pair-SFT = the three runs on the fixed first
  attempts): first attempts per training row: prefill head h + decode l tokens (h = problem prompt, l = prefix tokens, tokenizer-measured) = 2N*(h+l) + attention;
  screening + box scoring = a131's token counts (12.70M generated + 40.69M forward tokens, measured on the earlier pipeline = ESTIMATE for this one) at 2N per token,
  attention at the mean first-attempt context (ESTIMATE). The shared problem-selection pool is paid by all methods and left out.
GPU-hours = cumulative timing_s/step * n_gpus / 3600 (n_gpus from perf/throughput = tokens / time_per_step / n_gpus: 1 for every run). One record per step
  (the last log line of that step), 'gpu_hours_all_records' also counts re-executed steps of restarted runs.
MFU check (actor update only): counted = 6*N_verl*tot + 6*L*d_attn*rows*(P+R)^2 ; implied = perf/mfu/actor * 989e12 * timing_s/update_actor * n_gpus.
  ratio = counted / implied (median over steps). verl uses true per-sequence lengths, we use the mean (Jensen: counted attention is lower), so ratio <= 1 is expected.
  'seq2_factor' = (implied - dense)/counted_attention = E[s^2]/mean(s)^2 implied by verl's own number.
Pair-SFT: 64 sequences per step, no padding (a84_sft_train.py): 6N*tokens + 12*L*d_attn*64*(tokens/64)^2 with the step's mean length; n_gpus 1; time = elapsed_min.
Accuracy = mean of eval/<dir>_{aime24,aime25,hmmt25}/summary.json 'acc' (same as flops.json); step 0 = base model.
"""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import json, re, statistics, sys
from pathlib import Path
import os; sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a180_flops as A
L = A.L; E = A.E; BM = A.BM
OUT = Path((_REPO + "/paper/figures/data_1105/flops_exact.json"))
OLD = Path((_REPO + "/paper/figures/data_1105/flops.json"))
CFG = json.load(open((_ROOT + "/scratch/models/Qwen3-4B-Instruct-2507/config.json")))
NL, H, I, V = CFG["num_hidden_layers"], CFG["hidden_size"], CFG["intermediate_size"], CFG["vocab_size"]
HD, NH, NKV = CFG["head_dim"], CFG["num_attention_heads"], CFG["num_key_value_heads"]
DA = NH * HD
PER_LAYER = H * (DA + 2 * NKV * HD) + DA * H + 3 * H * I
N = NL * PER_LAYER + V * H            # exact matmul params (lm_head once)
N_VERL = NL * PER_LAYER + 2 * V * H   # verl's counter (embedding + head)
PEAK = 989e12; NS = 8; TPL = 30; DS_FRONT = 16; HEAD = 191.0924369747899    # HEAD measured below (asserted)
AT = 4 * NL * DA                      # attention FLOPs of one forward = AT * s^2 (full square)
KV = A.KV


def parse(log):
    st, op, allsec = {}, {}, 0.0
    for line in open(L / log, errors="replace"):
        line = re.sub(r"\x1b\[[0-9;]*m", "", line)
        m = re.search(r"\[MC\]\[OPSD\] step=(\d+) rows=(\d+) tokens=(\d+)", line)
        if m:
            op[int(m.group(1))] = (int(m.group(2)), int(m.group(3)))
        m = re.search(r"\bstep:(\d+) - (.*)", line)
        if m and "response_length/mean" in line and "timing_s/step" in line:
            d = {k: float(v) for k, v in KV.findall(m.group(2))}
            st[int(m.group(1))] = d; allsec += d["timing_s/step"]
    return st, op, allsec


def step_cost(v, kind, op):
    P, R, tot = v["prompt_length/mean"], v["response_length/mean"], v["perf/total_num_tokens"]
    rows = round(tot / (P + R)); npr = rows / NS; s = P + R
    ngpu = round(tot / v["perf/time_per_step"] / v["perf/throughput"]); assert ngpu >= 1, ngpu
    # dense
    gen_d = 2 * N * (npr * P + rows * R); old_d = 2 * N * tot; upd_d = 6 * N * tot
    # attention: full-square convention / causal
    gen_af = AT * rows * s ** 2; gen_ac = AT * (npr * P ** 2 / 2 + rows * (P * R + R ** 2 / 2))
    old_af = AT * rows * s ** 2; upd_af = 3 * AT * rows * s ** 2
    tch_d = tch_af = 0.0; tch_tok = 0.0
    if kind == "rlbt":
        r, tk = op; ln = (tk / r + HEAD + DS_FRONT) if r else 0.0; tch_tok = r * ln
        tch_d = 2 * N * tch_tok; tch_af = AT * r * ln ** 2
    elif kind in ("demo", "gold"):
        r = rows * v.get("self_distillation/reprompt_sample_fraction" if kind == "demo" else "rlsd/samples_with_ground_truth", 1.0)
        ln = (P + R + TPL + R) if kind == "demo" else (P + TPL + R); tch_tok = r * ln
        tch_d = 2 * N * tch_tok; tch_af = AT * r * ln ** 2
    ref = ((2 * N * tot, AT * rows * s ** 2) if "timing_s/ref" in v else (0.0, 0.0))
    dense = gen_d + old_d + upd_d + tch_d
    return dict(dense=dense, attn_full=gen_af + old_af + upd_af + tch_af, attn_causal=gen_ac + (old_af + upd_af + tch_af) / 2,
                gen=gen_d + gen_ac, old=old_d + old_af / 2, upd=upd_d + upd_af / 2, tch=tch_d + tch_af / 2, ref=sum(ref) if ref[0] else 0.0,
                sec=v["timing_s/step"] * ngpu, ngpu=ngpu, tch_tok=tch_tok, tot=tot, rows=rows, P=P, R=R)


def mfu_check(v):
    P, R, tot = v["prompt_length/mean"], v["response_length/mean"], v["perf/total_num_tokens"]; rows = round(tot / (P + R))
    ngpu = round(tot / v["perf/time_per_step"] / v["perf/throughput"])
    dense = 6 * N_VERL * tot; att = 1.5 * AT * rows * (P + R) ** 2   # verl: 6*L*dA*sum s^2
    imp = v["perf/mfu/actor"] * PEAK * v["timing_s/update_actor"] * ngpu
    return (dense + att) / imp, (imp - dense) / att


def prep_cost():
    import pandas as pd
    from transformers import AutoTokenizer
    from mc import context as ctx
    from mc.grade import boxed_answer
    tk = AutoTokenizer.from_pretrained((_ROOT + "/scratch/models/Qwen3-4B-Instruct-2507"))
    df = pd.read_parquet((_ROOT + "/scratch/data/mc_pfx_hedge_route.parquet"))
    hv = ctx.head_variant(); hh, ll, hd = [], [], []
    for e in df.extra_info:
        h = len(tk.encode(ctx.turn1_prompt(tk, e["problem"], hv), add_special_tokens=False))
        hh.append(h); ll.append(len(tk.encode(e["prefix"], add_special_tokens=False)))
        hd.append(h + len(tk.encode(ctx.FACT_TMPL.format(answer=boxed_answer(e["prefix"]) or ""), add_special_tokens=False)))
    head = sum(hd) / len(hd); assert abs(head - HEAD) < 1e-6, (head, HEAD)
    fa_d = 2 * N * sum(h + l for h, l in zip(hh, ll))
    fa_af = AT * sum((h + l) ** 2 for h, l in zip(hh, ll)); fa_ac = AT * sum(h ** 2 / 2 + h * l + l ** 2 / 2 for h, l in zip(hh, ll))
    ctxm = sum(h + l for h, l in zip(hh, ll)) / len(hh)
    toks = 12695520 + 40687565
    sc_d = 2 * N * toks; sc_af = AT * toks * ctxm; sc_ac = AT * toks * ctxm / 2   # per token: verl-style full = 4*L*dA*ctx ; causal average = half
    return dict(rows=len(hh), mean_head_tokens=sum(hh) / len(hh), mean_prefix_tokens=sum(ll) / len(ll), teacher_head_tokens=head,
                first_attempts=dict(dense=fa_d, attn_full=fa_af, attn_causal=fa_ac),
                screening_box_scoring_ESTIMATE=dict(tokens=toks, mean_context=ctxm, dense=sc_d, attn_full=sc_af, attn_causal=sc_ac),
                total=dict(dense=fa_d + sc_d, with_attn_full=fa_d + sc_d + fa_af + sc_af, with_attn_causal=fa_d + sc_d + fa_ac + sc_ac))


def main():
    base = sum(json.load(open(E / f"rl_base_{b}" / "summary.json"))["acc"] for b in BM) / 3
    old = json.load(open(OLD))["methods"]
    out = dict(_doc=__doc__, arch=dict(layers=NL, hidden=H, intermediate=I, heads=NH, kv_heads=NKV, head_dim=HD, vocab=V, N_exact=N, N_verl=N_VERL, peak_flops=PEAK),
               base_acc=base, methods={})
    prep = prep_cost(); out["prep_rlbt_fixed_first_attempts"] = prep
    PT = prep["total"]; summ = []
    for lab, (logs, pre, kind, chosen) in A.RUNS.items():
        st, op, allsec = {}, {}, 0.0
        for lg in logs:
            a, b, c = parse(lg); st.update(a); op.update(b); allsec += c
        steps = sorted(st); assert steps == list(range(1, steps[-1] + 1)), (lab, steps[:5])
        if kind == "rlbt":
            miss = [s for s in steps if s not in op]; assert not miss, (lab, miss[:5])
        cum = dict(dense=0.0, attn_full=0.0, attn_causal=0.0, sec=0.0, gen=0.0, old=0.0, upd=0.0, tch=0.0, ref=0.0, tch_tok=0.0, tot=0.0)
        recs, cs, rat, sq = {}, [], [], []
        for s in steps:
            x = step_cost(st[s], kind, op.get(s))
            for k in cum: cum[k] += x[k]
            recs[s] = dict(step=s, cum_flops=cum["dense"], cum_flops_attn_fullsq=cum["dense"] + cum["attn_full"], cum_flops_attn=cum["dense"] + cum["attn_causal"],
                           cum_gpu_hours=cum["sec"] / 3600, step_flops=x["dense"], step_gpu_hours=x["sec"] / 3600, tokens=x["tot"], P=x["P"], R=x["R"], teacher_tokens=x["tch_tok"])
            r1, r2 = mfu_check(st[s]); rat.append(r1); sq.append(r2)
        pts = [dict(step=0, acc=base, cum_flops=0.0, cum_flops_attn_fullsq=0.0, cum_flops_attn=0.0, cum_gpu_hours=0.0)]
        for s in steps:
            a = A.acc(pre, s)
            if a is not None:
                pts.append(dict(step=s, acc=a, **{k: recs[s][k] for k in ("cum_flops", "cum_flops_attn_fullsq", "cum_flops_attn", "cum_gpu_hours")}))
        fixed = lab in ("RLBT", "GRPO first-attempt")
        out["methods"][lab] = dict(logs=logs, eval_prefix=pre, teacher=kind, uses_fixed_first_attempts=fixed, n_gpus=1, steps_logged=steps[-1], per_step=[recs[s] for s in steps],
                                   accuracy=pts, gpu_hours_all_records=allsec / 3600,
                                   total_parts=dict(dense_and_attn_causal={k: cum[k] for k in ("gen", "old", "upd", "tch")}, ref_pass_unneeded=cum["ref"]),
                                   mfu_check=dict(ratio_counted_over_implied_median=statistics.median(rat), ratio_p10=sorted(rat)[len(rat) // 10], ratio_p90=sorted(rat)[9 * len(rat) // 10],
                                                  seq2_factor_median=statistics.median(sq)))
        last = max(p["step"] for p in pts)
        o = next((p for p in old[lab]["points"] if p["step"] == last), None)
        summ.append((lab, last, o and o["flops"], recs[last]["cum_flops"], recs[last]["cum_flops_attn_fullsq"], recs[last]["cum_flops_attn"], o and o["gpu_hours"],
                     recs[min(20, steps[-1])]["cum_gpu_hours"], recs[steps[-1]]["cum_gpu_hours"], statistics.median(rat), statistics.median(sq), allsec / 3600, cum["ref"]))
    # Pair-SFT
    byst = {}
    for l in open(L / "queue_pairshr_s3.log"):
        if l.startswith('{"step"'):
            r = json.loads(l); byst[r["step"]] = r
    c = dict(d=0.0, af=0.0, ac=0.0); recs = []
    for s in sorted(byst):
        t = byst[s]["tokens"]; Lm = t / 64; d = 6 * N * t; af = 3 * AT * 64 * Lm ** 2
        c["d"] += d; c["af"] += af; c["ac"] += af / 2
        recs.append(dict(step=s, cum_flops=c["d"], cum_flops_attn_fullsq=c["d"] + c["af"], cum_flops_attn=c["d"] + c["ac"], cum_gpu_hours=byst[s]["elapsed_min"] / 60, tokens=t))
    fin = recs[-1]; a92 = A.acc("f_pairshr_s3", 92)
    out["methods"]["Pair-SFT"] = dict(logs=["queue_pairshr_s3.log"], eval_prefix="f_pairshr_s3", teacher=None, uses_fixed_first_attempts=True, n_gpus=1, steps_logged=len(recs),
                                      per_step=recs, accuracy=[dict(step=0, acc=base, cum_flops=0.0, cum_flops_attn_fullsq=0.0, cum_flops_attn=0.0, cum_gpu_hours=0.0),
                                                              dict(step=92, acc=a92, **{k: fin[k] for k in ("cum_flops", "cum_flops_attn_fullsq", "cum_flops_attn", "cum_gpu_hours")})],
                                      gpu_hours_all_records=fin["cum_gpu_hours"], mfu_check=None)
    summ.append(("Pair-SFT", 92, old["Pair-SFT"]["points"][0]["flops"], fin["cum_flops"], fin["cum_flops_attn_fullsq"], fin["cum_flops_attn"], old["Pair-SFT"]["points"][0]["gpu_hours"],
                 None, fin["cum_gpu_hours"], None, None, fin["cum_gpu_hours"], 0.0))
    for lab, m in out["methods"].items():   # prep-inclusive accuracy rows
        for p in m["accuracy"]:
            if m["uses_fixed_first_attempts"] and p["step"] > 0:
                p["cum_flops_incl_prep"] = p["cum_flops"] + PT["dense"]; p["cum_flops_attn_fullsq_incl_prep"] = p["cum_flops_attn_fullsq"] + PT["with_attn_full"]
                p["cum_flops_attn_incl_prep"] = p["cum_flops_attn"] + PT["with_attn_causal"]
    Path(os.environ.get("RLBT_OUT", OUT)).write_text(json.dumps(out, indent=1))
    print(f"prep RLBT: dense {PT['dense']:.2e} attn-full {PT['with_attn_full']:.2e} causal {PT['with_attn_causal']:.2e}; head tokens {prep['teacher_head_tokens']:.1f}; N_exact {N:.4e}")
    print("method | last eval step | FLOPs old(2N/6N) -> new dense / +attn(causal, verl) / +attn(full square) | GPUh s20, s_end (old) | MFU ratio, seq2 factor | GPUh all records | ref pass")
    for t in summ:
        lab, last, o, d, af, ac, og, g20, gend, r, sq, al, ref = t
        print(f"{lab:19s} s{last:<3d} old {o:.3e} -> {d:.3e} / {ac:.3e} / {af:.3e} (x{d / o:.2f} x{ac / o:.2f} x{af / o:.2f}) | GPUh s20 {g20 if g20 is None else round(g20, 1)} s_end {gend:.1f} (old {og:.1f}) | "
              f"MFU {r if r is None else round(r, 3)} seq2 {sq if sq is None else round(sq, 2)} | all {al:.1f} | ref {ref:.2e}")


if __name__ == "__main__":
    main()
