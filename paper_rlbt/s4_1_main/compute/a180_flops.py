# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a180_flops.py (2026-11-09); only path lines differ (tests/check_copies.py).
r"""a180 (11-07, item 5b): training FLOPs vs accuracy for each method's seed-3 run -> paper/figures/data_1105/flops.json
Formula (as requested): FLOPs = 2N*gen + 6N*trained + 2N*(teacher + reference forward), N = 4.0e9, attention term ignored.
  gen      = rows * response_length/mean per step (rollout tokens; for RLBT/GRPO first-attempt = continuation only).
  trained  = perf/total_num_tokens per step (prompt incl. fixed first attempt + response of every row; the full sequence goes through
             forward+backward even where the loss is masked).
  teacher  = forward tokens of the teacher:
             RLBT: rows scored ([MC][OPSD] rows=) * (blind head H + mean continuation R); H = 160.4 = public runs' prompt_length/mean
                   on the same problems/template (est.).
             RLRT, SDPO(EMA): rows * self_distillation/reprompt_sample_fraction * (P + demo + 30 + R), demo = one correct own solution,
                   est. = R (mean response) tokens; 30 = template text (est.).
             RLSD (paper teacher): rows * rlsd/samples_with_ground_truth * (P + 30 + R) (teacher sees the gold answer only).
             GRPO full / GRPO first-attempt / Pair-SFT: 0.
  reference: 0 for every run — KL_COEF=0 / use_kl_loss=false everywhere, so no method needs it (the mc-stack logs show verl's ref pass
             executing anyway: timing_s/ref; it is included in gpu_hours but not in FLOPs, same rule as a131).
  extras (reported, not in 'flops'): prefill = 2N * prompts(32) * P per step (prefix caching); old_logprob = 2N * trained per step.
  Pair-SFT: 6N * sum of 'tokens' over its optimiser steps (log json lines), no generation.
  Offline (once, not in 'flops', in 'flops_incl_offline'): RLBT first attempts = 2N * sum of prefix tokens of the 1,190 training rows
             (the prefix text is a base-model sample; this is the cost of generating it if it were not already in the shared selection pool);
             the screening / box-scoring stages are taken from a131 (10-29, measured on the earlier le6000 prefix pipeline: 12.70M generated +
             40.69M forward tokens) as an estimate of the prefix-specific preparation of the current set. The shared problem-selection pool is
             paid by every method and is left out of all rows.
One record per step (last log line of that step; resumed steps counted once). gpu_hours = sum of timing_s/step / 3600 (one H100).
Accuracy = mean of eval/<dir>_{aime24,aime25,hmmt25}/summary.json 'acc' (480 rows each). Matched table: accuracy at RLBT step-20 budget,
linear interpolation in cumulative FLOPs between evaluated steps (base accuracy at 0 FLOPs); 'last_le' = last evaluated step within budget.
11-07 UPPER bound ('flops_upper', per point; the lower bound 'flops' above is unchanged): everything the lower bound leaves out, each term bounded from above:
  generation prefill WITHOUT prefix caching (every row prefills its prompt/prefix: 2N * rows * P) + 2N * rows * R; training 6N * trained (as lower);
  old log-prob forward 2N * trained (every run); reference forward 2N * trained where the log shows timing_s/ref (the mc-stack runs);
  teacher forward with an upper teacher context: RLBT blind head = 377 (max problem prompt of the public runs) + R; RLRT/SDPO demonstration = R_max of the
  step (instead of R); RLSD P + 30 + R;
  attention 2 * n_layer * n_ctx * d per token (n_layer 36, d 2,560, as requested), summed over a causal sequence of length L = n_layer * d * L^2 per forward,
  with E[L^2] <= L_max * L_mean (L_max = prompt_length/max + response_length/max of the step), times 1 (generation) + 3 (train fwd+bwd) + 1 (old log-prob)
  + 1 (reference, if run), plus the teacher sequences likewise; (QK^T + AV with d_attn = 32 x 128 = 4,096 would make this term 3.2x: 'flops_upper_attn_qkav');
  Pair-SFT: 6N * tokens + 3 * n_layer * d * L_max(17,408) * tokens.
  Preparation (RLBT, and the two other runs that use the same fixed first attempts: GRPO first-attempt, Pair-SFT) is INCLUDED in flops_upper:
  first attempts 2N * (377 + l) + n_layer * d * (377 + l)^2 per training row (l = its prefix tokens), screening/box-scoring (a131 token counts) at
  2N + 2 * n_layer * d * 16,168 per token (full context bound).
Budget curves ('budget_curves'): per method, peak accuracy within budget B = max accuracy over evaluated steps (step 0 = base, 0 cost) whose cumulative
cost <= B, for x = flops (lower), flops_incl_offline (lower + preparation), flops_upper, gpu_hours (sum of timing_s/step; preparation not logged).
NOTE the peak picks steps by TEST accuracy (optimistic in the same way for every method); 'chosen_step' is the validation-chosen step."""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import json, re, sys
from pathlib import Path
import os; sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO))
L = Path((_ROOT + "/scratch/logs")); E = Path((_ROOT + "/scratch/eval"))
OUT = Path((_REPO + "/paper/figures/data_1105/flops.json"))
N = 4.0e9; H_BLIND = 160.4; TPL = 30; BM = ("aime24", "aime25", "hmmt25")
NL, DM, QKAV = 36, 2560, 2 * 4096 / 2560; ATT = NL * DM; H_UP = 377; LCAP = 9000 + 7168; SFT_LMAX = 17408
PFX = "mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_"
RUNS = {   # label: (logs in step order, eval prefix, teacher kind, chosen step)
    "RLBT": ([PFX + "ds0.5K32_tcblind_kl0_chi0.28_mb16_dapoHb0_r7168b32.log", PFX + "ds0.5K32l0.25_tcblind_kl0_chi0.28_mb16_dapoHb0d_r7168b32.log"], "f_TdecayB0_s3", "rlbt", 20),
    "GRPO first-attempt": ([PFX + "ds0K0_kl0_chi0.28_mb16_dapoHc0_r7168b32.log", PFX + "ds0K0l0.25_kl0_chi0.28_mb16_dapoHc0d_r7168b32.log"], "f_Ctrl0_s3", None, 100),
    "GRPO full": (["queue_pub_grpo_s3.log"], "f_pub_grpo_s3", None, 100),
    "RLRT": (["queue_pub_rlrt_s3.log"], "f_pub_rlrt_s3", "demo", 60),
    "RLSD": (["queue_pub_rlsd_paper_s3.log"], "f_pub_rlsd_paper_s3", "gold", 100),
    "SDPO": (["queue_pub_sdpo_ema_s3.log"], "f_pub_sdpo_ema_s3", "demo", 20),
}
KV = re.compile(r"([\w/\.]+):(?:np\.float64\()?(-?[\d.]+(?:e[-+]?\d+)?)\)?")


def parse(log):
    st, opsd = {}, {}
    for line in open(L / log, errors="replace"):
        line = re.sub(r"\x1b\[[0-9;]*m", "", line)
        m = re.search(r"\[MC\]\[OPSD\] step=(\d+) rows=(\d+)", line)
        if m:
            opsd[int(m.group(1))] = int(m.group(2))
        m = re.search(r"\bstep:(\d+) - (.*)", line)
        if m and "response_length/mean" in line and "timing_s/step" in line:
            st[int(m.group(1))] = {k: float(v) for k, v in KV.findall(m.group(2))}
    return st, opsd


def step_cost(v, kind, opsd_rows):
    P, R, tot = v["prompt_length/mean"], v["response_length/mean"], v["perf/total_num_tokens"]
    rows = round(tot / (P + R)); gen = rows * R
    if kind == "rlbt":
        teach = opsd_rows * (H_BLIND + R)
    elif kind == "demo":
        teach = rows * v.get("self_distillation/reprompt_sample_fraction", 1.0) * (P + R + TPL + R)
    elif kind == "gold":
        teach = rows * v.get("rlsd/samples_with_ground_truth", 1.0) * (P + TPL + R)
    else:
        teach = 0.0
    return dict(rows=rows, P=P, R=R, gen=gen, trained=tot, teacher=teach, flops=2 * N * gen + 6 * N * tot + 2 * N * teach,
                prefill=2 * N * (rows / 8) * P, old_logprob=2 * N * tot, sec=v["timing_s/step"])


def step_upper(v, kind, opsd_rows):
    """Upper bound of one step's FLOPs: (dense, attention) - see the 11-07 doc."""
    P, R, tot = v["prompt_length/mean"], v["response_length/mean"], v["perf/total_num_tokens"]
    Pm, Rm = v["prompt_length/max"], v["response_length/max"]; rows = round(tot / (P + R)); L, Lm = P + R, Pm + Rm
    ref = 1 if "timing_s/ref" in v else 0; passes = 1 + 3 + 1 + ref                          # attention passes: gen, train fwd+bwd, old log-prob, reference
    if kind == "rlbt":
        rt, Lt, Ltm = opsd_rows, H_UP + R, H_UP + Rm
    elif kind == "demo":
        rt = rows * v.get("self_distillation/reprompt_sample_fraction", 1.0); Lt, Ltm = P + Rm + TPL + R, Pm + Rm + TPL + Rm
    elif kind == "gold":
        rt = rows * v.get("rlsd/samples_with_ground_truth", 1.0); Lt, Ltm = P + TPL + R, Pm + TPL + Rm
    else:
        rt, Lt, Ltm = 0, 0.0, 0.0
    dense = 2 * N * rows * (P + R) + 6 * N * tot + 2 * N * tot * (1 + ref) + 2 * N * rt * Lt  # gen (no prefix cache), train, old log-prob (+ ref), teacher
    att = ATT * (rows * Lm * L * passes + rt * Ltm * Lt)
    return dense, att


def curve(pts, key):
    """Step curve: sorted by cost, running max of accuracy -> [[cost, peak acc, step of the peak], ...] (only where the peak changes or cost grows)."""
    out, best = [], None
    for p in sorted(pts, key=lambda p: (p[key], p["step"])):
        if best is None or p["acc"] > best["acc"]:
            best = p
        out.append([p[key], best["acc"], best["step"]])
    return out


def peak_within(pts, key, B):
    ok = [p for p in pts if p[key] <= B]
    return max(ok, key=lambda p: p["acc"]) if ok else None


def acc(prefix, s):
    try:
        return sum(json.load(open(E / f"{prefix}_step{s}_{b}" / "summary.json"))["acc"] for b in BM) / 3
    except FileNotFoundError:
        return None


def main():
    base = sum(json.load(open(E / f"rl_base_{b}" / "summary.json"))["acc"] for b in BM) / 3
    out = {"_doc": __doc__, "N": N, "base_acc": base, "methods": {}}
    for lab, (logs, pre, kind, chosen) in RUNS.items():
        st, op = {}, {}
        for lg in logs:
            a, b = parse(lg); st.update(a); op.update(b)
        steps = sorted(st)
        assert steps == list(range(1, steps[-1] + 1)), (lab, steps[:5], len(steps))
        if kind == "rlbt":
            miss = [s for s in steps if s not in op]; assert not miss, (lab, miss[:5])
        cum, c, pts = {}, dict(flops=0.0, gen=0.0, trained=0.0, teacher=0.0, prefill=0.0, old_logprob=0.0, sec=0.0, up_dense=0.0, up_att=0.0), []
        for s in steps:
            x = step_cost(st[s], kind, op.get(s, 0)); x["up_dense"], x["up_att"] = step_upper(st[s], kind, op.get(s, 0))
            for k in c: c[k] += x[k]
            cum[s] = dict(c)
        for s in steps:
            a = acc(pre, s)
            if a is not None:
                pts.append(dict(step=s, acc=a, flops=cum[s]["flops"], flops_full=cum[s]["flops"] + cum[s]["prefill"] + cum[s]["old_logprob"],
                                gpu_hours=cum[s]["sec"] / 3600, gen_tok=cum[s]["gen"], trained_tok=cum[s]["trained"], teacher_tok=cum[s]["teacher"],
                                flops_upper=cum[s]["up_dense"] + cum[s]["up_att"], flops_upper_attn_qkav=cum[s]["up_dense"] + QKAV * cum[s]["up_att"],
                                upper_attention_part=cum[s]["up_att"]))
        out["methods"][lab] = dict(logs=logs, eval_prefix=pre, teacher=kind, chosen_step=chosen, steps_logged=steps[-1],
                                   mean_P=sum(st[s]["prompt_length/mean"] for s in steps) / len(steps), mean_R=sum(st[s]["response_length/mean"] for s in steps) / len(steps),
                                   points=pts)
    # Pair-SFT
    pl = [json.loads(l) for l in open(L / "queue_pairshr_s3.log") if l.startswith('{"step"')]
    byst = {r["step"]: r for r in pl}
    tok = sum(r["tokens"] for r in byst.values()); mins = max(r["elapsed_min"] for r in byst.values())
    out["methods"]["Pair-SFT"] = dict(logs=["queue_pairshr_s3.log"], eval_prefix="f_pairshr_s3", teacher=None, chosen_step=92, steps_logged=max(byst),
                                      points=[dict(step=92, acc=acc("f_pairshr_s3", 92), flops=6 * N * tok, flops_full=6 * N * tok, gpu_hours=mins / 60,
                                                   gen_tok=0, trained_tok=tok, teacher_tok=0, flops_upper=6 * N * tok + 3 * ATT * SFT_LMAX * tok,
                                                   flops_upper_attn_qkav=6 * N * tok + QKAV * 3 * ATT * SFT_LMAX * tok, upper_attention_part=3 * ATT * SFT_LMAX * tok)])
    # offline: RLBT first attempts
    import pandas as pd
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained((_ROOT + "/scratch/models/Qwen3-4B-Instruct-2507"))
    df = pd.read_parquet((_ROOT + "/scratch/data/mc_pfx_hedge_route.parquet"))
    plen = [len(tk.encode(e["prefix"], add_special_tokens=False)) for e in df.extra_info]; ptok = sum(plen)
    off = dict(prefix_rows=len(df), prefix_tokens=ptok, first_attempt_gen_flops=2 * N * ptok,
               screening_and_box_scoring_flops_a131=2 * N * (12695520 + 40687565),
               note="first attempts are base samples already drawn for problem selection (shared pool); screening/box-scoring numbers are a131's measurement on the earlier prefix pipeline (estimate)")
    off["total"] = off["first_attempt_gen_flops"] + off["screening_and_box_scoring_flops_a131"]
    up_fa = sum(2 * N * (H_UP + l) + ATT * (H_UP + l) ** 2 for l in plen); up_sc = (12695520 + 40687565) * (2 * N + 2 * ATT * LCAP)
    off.update(upper_first_attempts=up_fa, upper_screening=up_sc, upper_total=up_fa + up_sc)
    out["offline_rlbt"] = off
    for lab in ("RLBT", "GRPO first-attempt", "Pair-SFT"):
        for p in out["methods"][lab]["points"]:
            p["flops_incl_offline"] = p["flops"] + off["total"]
            p["flops_upper"] += off["upper_total"]; p["flops_upper_attn_qkav"] += off["upper_total"]
    # matched-FLOPs at RLBT step 20
    budget = next(p["flops"] for p in out["methods"]["RLBT"]["points"] if p["step"] == 20)
    tab = {}
    for lab, m in out["methods"].items():
        pts = [dict(step=0, acc=base, flops=0.0)] + m["points"]
        le = [p for p in pts if p["flops"] <= budget]; gt = [p for p in pts if p["flops"] > budget]
        interp = None
        if le and gt:
            a, b = le[-1], gt[0]; interp = a["acc"] + (b["acc"] - a["acc"]) * (budget - a["flops"]) / (b["flops"] - a["flops"])
        elif le and le[-1]["flops"] == budget:
            interp = le[-1]["acc"]
        steps_eq = None
        if lab != "Pair-SFT":
            cumf = [0.0] + [p["flops"] for p in m["points"]]
        chosen = next((p for p in m["points"] if p["step"] == m["chosen_step"]), None)
        tab[lab] = dict(last_le_step=le[-1]["step"], last_le_acc=le[-1]["acc"], acc_interp_at_budget=interp,
                        chosen_step=m["chosen_step"], chosen_acc=chosen and chosen["acc"], chosen_flops=chosen and chosen["flops"],
                        chosen_flops_over_budget=chosen and chosen["flops"] / budget, chosen_gpu_hours=chosen and chosen["gpu_hours"])
    out["matched_at_RLBT_step20"] = dict(budget_flops=budget, table=tab)
    # 11-07 budget curves (peak accuracy within budget), both bounds + GPU-hours
    curves, grid = {}, [10 ** (16.5 + 0.1 * i) for i in range(31)]
    for lab, m in out["methods"].items():
        pts = [dict(step=0, acc=base, flops=0.0, flops_incl_offline=0.0, flops_upper=0.0, gpu_hours=0.0)] + [{**p, "flops_incl_offline": p.get("flops_incl_offline", p["flops"])} for p in m["points"]]
        curves[lab] = {k: dict(steps=curve(pts, k), grid=[[B, (lambda q: q and [q["acc"], q["step"]])(peak_within(pts, k, B))] for B in grid] if k != "gpu_hours" else None)
                       for k in ("flops", "flops_incl_offline", "flops_upper", "gpu_hours")}
    out["budget_curves"] = dict(grid_flops=grid, methods=curves, note="peak = max TEST accuracy over evaluated steps within budget (step 0 = base at cost 0)")
    bu = next(p["flops_upper"] for p in out["methods"]["RLBT"]["points"] if p["step"] == 20)
    out["matched_at_RLBT_step20_upper"] = dict(budget_flops_upper=bu, table={lab: dict(peak=(lambda q: q and dict(step=q["step"], acc=q["acc"], flops_upper=q["flops_upper"]))(
        peak_within([dict(step=0, acc=base, flops_upper=0.0)] + m["points"], "flops_upper", bu)),
        chosen_flops_upper_over_budget=next((p["flops_upper"] / bu for p in m["points"] if p["step"] == m["chosen_step"]), None)) for lab, m in out["methods"].items()})
    Path(os.environ.get("RLBT_OUT", OUT)).write_text(json.dumps(out, indent=1))
    print(f"budget (RLBT step 20) = {budget:.3e} FLOPs; offline RLBT = {off['total']:.3e} (prefix tok {ptok:,}); upper: budget {bu:.3e}, offline {off['upper_total']:.3e}")
    for lab, t in out["matched_at_RLBT_step20_upper"]["table"].items():
        cp = next(p for p in out["methods"][lab]["points"] if p["step"] == out["methods"][lab]["chosen_step"])
        print(f"  UPPER {lab:20s} chosen s{out['methods'][lab]['chosen_step']} upper {cp['flops_upper']:.2e} (x{t['chosen_flops_upper_over_budget']:.2f}, lower x{cp['flops'] / budget:.2f}) "
              f"attn share {cp['upper_attention_part'] / cp['flops_upper']:.2f} | peak within RLBT-s20 upper budget: {t['peak']}")
    for lab, t in tab.items():
        m = out["methods"][lab]
        print(f"{lab:20s} P {m.get('mean_P', 0):6.0f} R {m.get('mean_R', 0):6.0f} | chosen s{t['chosen_step']} acc {t['chosen_acc']:.3f} flops {t['chosen_flops']:.2e} (x{t['chosen_flops_over_budget']:.2f}) "
              f"{t['chosen_gpu_hours']:.1f} GPUh | at budget: last s{t['last_le_step']} {t['last_le_acc']:.3f} interp {t['acc_interp_at_budget'] if t['acc_interp_at_budget'] is None else round(t['acc_interp_at_budget'], 3)}")


if __name__ == "__main__":
    main()
