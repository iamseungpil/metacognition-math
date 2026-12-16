# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a131_flops.py (2026-11-09); only path lines differ (tests/check_copies.py).
r"""a131 (10-29): compute (FLOP) accounting for the paper -> paper/figures/data_flops.json

ACCOUNTING RULES (dense-transformer approximation; read this first)
  * N = parameter count; our policy and our teacher are both Qwen3-4B-Instruct-2507, N = 4.0e9.
  * forward pass = 2*N FLOPs per token; training (forward + backward) = 6*N per token; generation = 2*N per generated token
    plus a prompt prefill of 2*N per prompt token.  The attention term (quadratic in context length) is IGNORED everywhere;
    paper/figures/compute_table.py includes it (and gets ~10% more for the 6k-token prefix rows).  Gradient checkpointing
    (an extra forward) is ignored.  Evaluation FLOPs are not counted (identical protocol for every method).
  * One RL step = 32 prompts x 8 rollouts = 256 rows.  Per step, from the training log (verl metrics response_length/mean,
    prompt_length/mean; [MC][TCTX] lines):
      rollout generation = 2N * 256 * R  +  2N * 32 * P   (prompt incl. the fixed prefix is prefilled once per prompt: prefix caching)
      training           = 6N * 256 * (P+R)   (update; the prompt/prefix tokens are read by forward and backward but carry no loss)
                         + 2N * 256 * (P+R)   (old-log-prob forward that verl runs before the update)
      teacher scoring    = 2N * sum over scored rows of (teacher context + response tokens)   (ONE forward, top-32 KL; the
                           teacher is the frozen initial policy)
    P = prompt tokens incl. prefix, R = response tokens.  The reference-model pass that verl also runs is NOT counted for any
    run: KL_COEF=0 everywhere, so no method needs it (the logs show it executing; counting it would add 2N*256*(P+R) per step to all).
  * Preparation (one-time, shared): selection pool = base model, 9,600 problems x 4 samples, <=8,192 tokens (generation;
    151M tokens, paper/sections/en/app_compute.tex from compute_table.py preparation()); used by every method (problem selection).
    Prefix methods (ours, same-data GRPO, OPSD/RLSD/SDPO/RLRT matched, Pair-SFT) additionally pay the screening stage
    (46,656 base continuations, exact n_tok = 12,695,520 generated tokens) and the forward-only box scoring (40,687,565 tokens, plan.json tree_tokens).
    The whole preparation pipeline is charged to the 20-step runs although they use only 640 prefix rows of ~3,600 (conservative against us).
  * Flags: "measured" = tokens counted from our logs; "est." = assumption written next to it.
  * Matched SDPO/RLSD/RLRT/OPSD runs do not exist at the 20-step prefix protocol: their rollout lengths are taken from same-data
    GRPO (hedgeC) and ONLY the teacher forward is added, with context sizes estimated from the official recipes
    (docs/paper_notes/baselines_config_1029.md sec. 4): SDPO/RLRT teacher context = P + one correct sibling (est. = R tokens) + R,
    on est. 50% of rows (rows with a correct sibling); RLSD = P + 30 + R on all rows (gold answer only); OPSD = P + 500 (est. privileged
    reference solution) + R on all rows.
  * Pair-SFT: data come from the shared pool + screening (no extra generation); SFT = 6N * sum of 'tokens' of the 120 optimiser steps
    (prompt+prefix+bridge+solution; checkpoints/a84_sft_pair_s{3,5}/it1/train_log.jsonl).
  * Literature (offline distillation): generation = 2*N_teacher_active * tokens, SFT = 6*N_student * tokens * epochs, tokens = samples * avg
    trace length.  Every unreported quantity is replaced by its LOWEST cited value (avg length 3.6K tokens = s1 Table 7 pool average;
    epochs 1) and the entry is marked lower bound; "total_if_L11.5K" uses 11.5K (OpenThoughts Table 22) as a longer-trace reference.
    A proprietary teacher (Gemini) or an unreported number of generated samples -> generation FLOPs "not reported" and left out.
"""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import json
import re
import statistics as S
from pathlib import Path

N = 4.0e9
ROWS, PROMPTS = 256, 32
LOGS = (_ROOT + "/scratch/logs/queue_rl_%s.log")
CK = (_ROOT + "/scratch/checkpoints")
OUT = Path((_REPO + "/paper/figures/data_flops.json"))
POOL_TOK, SCREEN_TOK, BOX_FWD_TOK = 151e6, 12_695_520, 40_687_565
BLIND_CTX, DOUBT_NOTE = 200, 20       # same constants as compute_table.py (F_BLIND, F_DOUBT)
ACC = {"base": .454, "grpo_full": .481, "grpo_same": .453, "pair_sft": .5245, "ours": .556, "ours_route": .532}   # AIME24/25+HMMT25 avg@16, docs/RESULTS_cd9.md + data_behavior.json


def parse(name):
    t = re.sub(r"\x1b\[[0-9;]*m", "", open(LOGS % name, errors="ignore").read())
    st = {}
    for m in re.finditer(r"step:(\d+) - (.*)", t):
        d = dict(re.findall(r"([\w/]+):(?:np\.float64\()?(-?[\d.eE+-]+)", m.group(2)))
        if "response_length/mean" in d:
            st[int(m.group(1))] = {k: float(v) for k, v in d.items()}
    tc = {int(a): (int(b), int(c), int(d)) for a, b, c, d in re.findall(r"\[MC\]\[TCTX\] step=(\d+) mode=\w+ rows=\d+ blind_rows=(\d+) doubt_rows=(\d+) tokens=(\d+)", t)}
    return st, tc


def steps_of(runs, lo=1, hi=20):
    """runs = [(logname, first, last)] -> list of (P, R, tctx or None) per step."""
    out = []
    for name, a, b in runs:
        st, tc = parse(name)
        for s in range(a, b + 1):
            out.append((st[s]["prompt_length/mean"], st[s]["response_length/mean"], tc.get(s), st[s].get("timing_s/step", 0)))
    return out


def parts_rl(steps, teacher):
    g = t = te = hrs = 0.0
    tok = dict(gen=0.0, train=0.0, teacher=0.0)
    for P, R, tc, sec in steps:
        g += 2 * N * ROWS * R + 2 * N * PROMPTS * P
        T = ROWS * (P + R)
        t += 8 * N * T
        hrs += sec / 3600
        tok["gen"] += ROWS * R; tok["train"] += T
        if teacher == "measured":        # route teacher: blind rows ~200 + R, doubt rows P + 20 + R (tokens = exact response tokens scored)
            b, d, resp = tc
            n = resp + b * BLIND_CTX + d * (P + DOUBT_NOTE)
        elif teacher == "sdpo":          # est.: 50% rows have a correct sibling; context P + R(sibling) + R
            n = 0.5 * ROWS * (P + 2 * R)
        elif teacher == "rlsd":          # est.: gold answer only
            n = ROWS * (P + 30 + R)
        elif teacher == "opsd":          # est.: 500-token privileged reference solution
            n = ROWS * (P + 500 + R)
        else:
            n = 0.0
        te += 2 * N * n; tok["teacher"] += n
    k = len(steps)
    return dict(rollout_generation=g, teacher_scoring=te, training=t, steps=k, gpu_hours_one_h100=hrs, mean_prompt=S.mean(s[0] for s in steps),
                mean_response=S.mean(s[1] for s in steps), tokens={a: b for a, b in tok.items()})


DATA_GEN = dict(selection_pool=2 * N * POOL_TOK, screening=2 * N * SCREEN_TOK, box_scoring_forward=2 * N * BOX_FWD_TOK)
PREFIX_PREP = DATA_GEN["selection_pool"] + DATA_GEN["screening"] + DATA_GEN["box_scoring_forward"]
POOL_ONLY = DATA_GEN["selection_pool"]


def method(key, label, parts, data_gen, flags, acc=None, note=""):
    p = {k: parts.get(k, 0.0) for k in ("rollout_generation", "teacher_scoring", "training")}
    p["data_generation"] = data_gen
    tot = sum(p.values())
    return dict(key=key, label=label, parts=p, total=tot, flags=flags, accuracy=acc, note=note, details={k: v for k, v in parts.items() if k not in p})


def avg_parts(ps):
    keys = ("rollout_generation", "teacher_scoring", "training", "gpu_hours_one_h100", "mean_prompt", "mean_response")
    o = {k: S.mean(p[k] for p in ps) for k in keys}
    o["steps"] = ps[0]["steps"]
    o["tokens"] = {k: S.mean(p["tokens"][k] for p in ps) for k in ps[0]["tokens"]}
    return o


def main():
    M = []
    # ours: seed 3 = hedgeT_s3 steps 1-10 (teacher weight 1) + Tdecay_s3 steps 11-20 (0.25); seed 5 = TdecayX_s5 steps 1-20
    ours = [parts_rl(steps_of([("hedgeT_s3", 1, 10), ("Tdecay_s3", 11, 20)]), "measured"), parts_rl(steps_of([("TdecayX_s5", 1, 20)]), "measured")]
    same_steps = [steps_of([("hedgeC_s3", 1, 20)]), steps_of([("hedgeC_s5", 1, 20)])]
    same = [parts_rl(s, None) for s in same_steps]
    full = parts_rl(steps_of([("grpo_s3", 1, 60)]), None)
    m = dict(rollout_generation="measured", training="measured", teacher_scoring="measured (response tokens) + est. (teacher contexts: 200 blind / P+20 doubt)", data_generation="measured (tokens), shared pipeline")
    # 10-29: the method is B (blind teacher on every row), seed 3 = TdecayB_s3 steps 1-20; the route variant is kept as an ablation row
    b = parts_rl(steps_of([("TdecayB_s3", 1, 20)]), "measured")
    M.append(method("ours", "Ours", b, PREFIX_PREP, m, ACC["ours"], "20 steps, seed 3; teacher = blind on all rows (200 + R)"))
    M.append(method("ours_route", "Ours, routing variant", avg_parts(ours), PREFIX_PREP, m, ACC["ours_route"], "20 steps, mean of seeds 3 and 5; teacher = route mode (blind rows 200 + R, doubt rows P + 20 + R)"))
    M[-1]["per_seed_total"] = [sum(p[k] for k in ("rollout_generation", "teacher_scoring", "training")) + PREFIX_PREP for p in ours]
    M.append(method("grpo_same", "GRPO (same data)", avg_parts(same), PREFIX_PREP, dict(rollout_generation="measured", training="measured", teacher_scoring="none", data_generation="measured"),
                    ACC["grpo_same"], "hedgeC s3/s5, 20 steps"))
    M.append(method("grpo_full", "GRPO (full solutions)", full, POOL_ONLY, dict(rollout_generation="measured", training="measured", teacher_scoring="none", data_generation="measured (pool only)"),
                    ACC["grpo_full"], "grpo_s3, 60 steps, no prefix (P=162, R=5,536, cap 12,288)"))
    base = avg_parts(same)
    for key, lab, mode, note in (("sdpo", "SDPO", "sdpo", "est.: sibling-reprompt teacher on 50% rows"), ("rlrt", "RLRT", "sdpo", "est.: same teacher cost as SDPO (RLRT does not exclude self)"),
                                 ("rlsd", "RLSD", "rlsd", "est.: teacher sees gold answer only"), ("opsd", "OPSD", "opsd", "est.: teacher sees 500-token reference solution")):
        pp = [parts_rl(s, mode) for s in same_steps]
        M.append(method(key, lab, avg_parts(pp), PREFIX_PREP, dict(rollout_generation="est. (= same-data GRPO)", training="est. (= same-data GRPO)", teacher_scoring="est.", data_generation="measured"),
                        None, note + "; rollout/training lengths borrowed from hedgeC"))
    sft = []
    for s in (3, 5):
        sft.append(sum(json.loads(l)["tokens"] for l in open(f"{CK}/a84_sft_pair_s{s}/it1/train_log.jsonl")))
    sft_tok = S.mean(sft)
    M.append(method("pair_sft", "Pair-SFT", dict(training=6 * N * sft_tok), PREFIX_PREP, dict(training="measured (sum of tokens, 120 steps)", data_generation="measured; solutions come from the shared pool"),
                    ACC["pair_sft"], "SFT tokens %.1fM (mean of seeds 3, 5), 7,680 sequences" % (sft_tok / 1e6)))
    M[-1]["details"]["sft_tokens"] = sft_tok

    LIT = literature()
    out = dict(_doc=__doc__.split("ACCOUNTING RULES")[0].strip() + " See the top of a131_flops.py for the rules.", N=N, rows_per_step=ROWS, prompts_per_step=PROMPTS,
               data_generation_parts=DATA_GEN, prefix_prep_total=PREFIX_PREP, pool_only_total=POOL_ONLY, methods=M, literature=LIT,
               base_accuracy=ACC["base"])
    import os; Path(os.environ.get("RLBT_OUT", OUT)).write_text(json.dumps(out, indent=1))
    for x in M:
        print("%-10s total %.2e  gen %.2e tea %.2e trn %.2e data %.2e acc %s" % (x["key"], x["total"], *[x["parts"][k] for k in ("rollout_generation", "teacher_scoring", "training", "data_generation")], x["accuracy"]))
    for x in LIT:
        print("%-28s gen %s sft %.2e total %.2e (L11.5K %.2e)" % (x["key"], "%.2e" % x["gen_flops"] if x["gen_flops"] else "n/r", x["sft_flops"], x["total_lower"], x["total_if_L11p5K"]))


L_LOW, L_HIGH = 3.6e3, 11.5e3


def lit_entry(key, label, arxiv, n_samples, gen_samples, teacher_active, student, epochs, avg_len, aime, cite, notes, student_label):
    """epochs/avg_len None = not reported -> lowest cited value, lower bound.  gen_samples None = number of generated samples not reported;
    teacher_active None = proprietary teacher."""
    L = avg_len or L_LOW
    ep = epochs or 1
    gen = None
    if teacher_active and gen_samples:
        gen = 2 * teacher_active * gen_samples * L
    sft = 6 * student * n_samples * L * ep
    hi_L = avg_len or L_HIGH
    gen_hi = 2 * teacher_active * gen_samples * hi_L if teacher_active and gen_samples else 0
    return dict(key=key, label=label, arxiv=arxiv, traces_sft=n_samples, traces_generated=gen_samples, teacher_active_params=teacher_active, student_params=student,
                student=student_label, epochs=epochs, avg_len_tokens=avg_len, avg_len_used=L, aime24=aime, gen_flops=gen, sft_flops=sft, total_lower=(gen or 0) + sft,
                total_if_L11p5K=gen_hi + 6 * student * n_samples * hi_L * ep, lower_bound=not (epochs and avg_len and (gen is not None)),
                citation=cite, notes=notes)


def literature():
    return [
        lit_entry("s1", "s1-32B", "2501.19393", 1000, 59029, None, 32e9, 5, None, 50.0,
                  "arXiv 2501.19393: s1K = 1,000 samples (Sec. 2); 59,029 pool traces from Gemini 2.0 Flash Thinking (Sec. 2.1, Table 7 avg thinking 3.6K tokens); 5 epochs, 315 steps (App. D); AIME24 50.0 (Table 1; 56.7 with budget forcing)",
                  "Teacher Gemini: parameter count not disclosed -> generation FLOPs not reported (SFT only). s1K avg length not reported: 3.6K = whole-pool average (Table 7).", "Qwen2.5-32B-Instruct"),
        lit_entry("limo", "LIMO", "2502.03387", 800, None, None, 32e9, 15, None, 63.3,
                  "arXiv 2502.03387: ~800 SFT samples (Sec. 1), selected from 2,125 questions, solutions by DeepSeek R1 / R1-Distill-Qwen-32B / QwQ-32B 'multiple solutions' (Sec. 3.1.2); 15 epochs, batch 64 (Sec. 4.1); AIME24 63.3 (Table 1)",
                  "Number of generated candidate solutions and avg length not reported -> generation FLOPs not reported; SFT uses 3.6K as lowest cited length.", "Qwen2.5-32B-Instruct"),
        lit_entry("openthoughts3", "OpenThinker3-7B", "2506.04178", 1.2e6, 1.2e6, 32e9, 7e9, 5, 11.5e3, 69.0,
                  "arXiv 2506.04178: OpenThoughts3-1.2M, teacher QwQ-32B (Sec. 4-5), 16x answers per question; 5 epochs for >31.6K examples (App. Table 9); avg reasoning trace 11.5K tokens for the default 12K-instance set (App. Table 22); AIME24 69.0 (Table 1)",
                  "Generation counts only the 1.2M kept traces (discarded samples not reported) -> lower bound. 11.5K measured on a 12K-instance subset.", "Qwen2.5-7B-Instruct"),
        lit_entry("light_r1", "Light-R1-32B", "2503.10460", 70000, 76000, 37e9, 32e9, None, None, 76.6,
                  "arXiv 2503.10460: ~76k questions sent to DeepSeek-R1, >70k SFT examples kept (Sec. 3.1); stage-2 3k examples extra; epochs and length not reported; DeepSeek-R1 671B total (Sec. 1), 37B active (arXiv 2501.12948 Table); AIME24 76.6 (Table 2); 6 h on 12 H800 (Sec. 1)",
                  "Stage 1 only; stage 2 (3k) + DPO + difficulty filtering with R1 not counted -> lower bound. Epochs not reported (1 used).", "Qwen2.5-32B-Instruct"),
        lit_entry("r1_distill", "R1-Distill-Qwen-32B", "2501.12948", 800000, 800000, 37e9, 32e9, 2, None, 72.6,
                  "arXiv 2501.12948: ~600k reasoning + ~200k non-reasoning = 800k samples (App. B.3.3); fine-tune 2-3 epochs (App. B.4.3); R1 / V3 37B activated of 671B (Table: Activated Params); AIME24 72.6 (Table 15)",
                  "Avg trace length not reported (3.6K lowest cited); epochs 2-3 (2 used).", "Qwen2.5-32B"),
        lit_entry("sky_t1", "Sky-T1-32B-Preview", "NovaSky blog", 17000, 17000, 32e9, 32e9, 3, None, 43.3,
                  "NovaSky Sky-T1 blog (novasky-ai.github.io/posts/sky-t1): 17K examples (5k code, 10k math, 1k other), teacher QwQ-32B-Preview, 3 epochs, 19 h on 8 H100, <$450; AIME24 43.3",
                  "Avg trace length not reported (3.6K lowest cited). Reported GPU time 19 h x 8 H100 for SFT.", "Qwen2.5-32B-Instruct"),
        lit_entry("bespoke", "Bespoke-Stratos-32B", "Bespoke blog", 17000, 17000, 37e9, 32e9, None, None, 63.3,
                  "Bespoke Labs blog (bespokelabs.ai/blog/bespoke-stratos-...): 17k examples, teacher DeepSeek-R1, data generated in 1.5 h; AIME2024 63.3; epochs, length, GPUs not reported",
                  "Student base of the 32B model not stated in the fetched text (listed as 32B in s1 Table 1). Epochs not reported (1 used).", "32B (base not stated)"),
    ]


if __name__ == "__main__":
    main()
