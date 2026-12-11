# Pre-launch audit: relaunch on standard DAPO data (2026-10-31)

Read-only pass. No code, data, queue, git, wandb or HF was changed. Nothing was killed.
Only CPU checks were run (scripts in the session scratchpad, which read the HF cache in offline mode).

Sources read:
- Code: `mc/run.sh`, `mc/trainer.py`, `mc/train_hook.py`, `mc/pool.py`, `mc/probe.py`, `mc/grade.py`, `mc/rollout.py`, `mc/context.py`, `configs/countdown_6arm.yaml`.
- Launchers (`/hdd_data/seungpil/scratch/analysis/u_checks_0925/`): `a78p_tdecay_long.sh`, `a78q_hedgeC_long.sh`, `a77_dapo.py`, `a77_dapo.sh` (= `scripts/remote/a77_dapo.sh`), `a126_model_data.py`, `a126_prep.sh`, `a130_pub_train.sh`, `a130_build_data.py`, `a130_reward.py`, `a141_pub_train.sh`, `a141_pub_data.py`, `a141_q8_train.sh`, `a141_pair_q17.sh`, `a134_pair_shared.sh`, `a134_pair_shared_data.py`, `a84_sft_data.py`, `a84_sft_train.py`, `a117_full_eval.sh`, `a120_ext_eval.sh`, `a79_gen.py`.
- Vendored public code: `/hdd_data/seungpil/ext/self-distillation-analysis` (`verl/trainer/main_ppo.py`, `verl/trainer/config/user.yaml`, `legacy_data.yaml`).
- Notes: `icml_audit_1030.md`, `baselines_config_1029.md` (§9 and the 10-30 correction), `overlap_1029.md`, `compute_lit_1029.md`. Ledger `docs/RESULTS_cd9.md` L2788–2863.
- Papers: `/hdd_data/seungpil/tmp/pubpapers/2605.10781.txt` (RLRT) and the others listed in `icml_audit_1030.md`.

## 0. Measured facts used below (new checks, 10-31)

Raw file: `/hdd_data/seungpil/scratch/hf_home/hub/datasets--BytedTsinghua-SIA--DAPO-Math-17k/snapshots/65877096c24ffa7abc4e4fa5edb95cf3413a5674/data/dapo-math-17k.parquet`.
Our code reads it with `load_dataset("BytedTsinghua-SIA/DAPO-Math-17k")` from that cache (`a77_dapo.py` L24).

| Fact | Value |
|---|---|
| Rows | 1,791,700 (one column `prompt`, `reward_model.ground_truth`, `extra_info.index`) |
| Unique prompt strings | 17,398 (16,903 appear 100x; 475 appear 200x; 20 appear 300–400x) |
| Unique `extra_info.index` | 17,917 (more ids than prompts: the same prompt has several ids) |
| Every prompt has the DAPO head and tail | yes (`a77_dapo.py` HEAD/TAIL regexes match all) |
| Prompts with CJK characters (Chinese problems) | 3,282 (18.9%); non-CJK 14,116 |
| Exact prompts with 2+ different gold answers | 7 |
| `key()` groups (first 80 chars, `a53_hard_dev.py` L21–22) with different golds | 143 groups; 17,255 unique stripped texts collapse to 15,868 keys |
| Gold format | all 2,251 distinct golds are integers ("original answer is k√m, give k+m" rewrites: about 2,800 prompts) |
| Overlap with AIME24 / AIME25 / HMMT25 (char 13-gram Jaccard ≥ .5, method of `overlap_1029.md`) | 0 / 0 / 0 |
| Overlap with MATH-500 (same method, whole DAPO) | 22 problems (10 with the same gold). The `key()` rule catches only 13. |

Two numbers from the ledger that matter for the design:
- B s3 on the old data: 62–67 min per step, **44–47% of continuations truncated at 7,168** (`RESULTS_cd9.md` L2859).
- Main-table rule since 10-30: the B break guard logs only (`PFX_GUARD_ABS=9`), because the baselines have no guard (`RESULTS_cd9.md` L2844).

## 1. Findings ranked by severity

### Critical (fix before any launch)

**C1. Every launcher still points at the old curated data or old names. A relaunch would silently reuse old checkpoints and old evaluations.**
- `a78p_tdecay_long.sh` L15: `TR=$D/data/mc_pfx_hedge_route.parquet` is hard-coded (no env override).
- `a78q_hedgeC_long.sh` L11: same hard-coded file.
- `a130_pub_train.sh` L15: `DATA=$D/data/pub_train_hedgeprobs.parquet` hard-coded; L17 lineage `${ARM}_s${SEED}` has no data tag, and L87 `resume_mode=auto` resumes from the old `checkpoints/pub/<arm>_s3`.
- `a134_pair_shared.sh` L9/L11: model hard-coded to 4B; `[ -s $W/data.jsonl ] ||` skips the data build if the old file exists, and `a84_sft_train.py` prints "already trained" and returns.
- `a78p` L28: `train()` returns early when `TRAIN_DONE` has `steps=N`. L38: the keeper skips a step whose `.kept` exists, so new weights are never kept and the evaluation reads the old weights.
- `a78p` L45/L55: the lineage tag `dapoH${VTAG}_r${RL}b${TB}` does not contain the model or the data. `mc/run.sh` L183 `RUN_ENV` does not contain `MODEL_PATH`. Two models with the same VTAG share one checkpoint folder.
- Evaluation: `a117_full_eval.sh` L10–14 and `a120_ext_eval.sh` L10–14 skip a benchmark when `eval/f_<NAME>_<bench>/texts.jsonl` exists, and `mc/rollout.py` L77–92 reuses `models/merged_<NAME>_step<N>` when it exists.

Fix: one new namespace for the whole relaunch (for example prefix `std_` in every TAG, VNAME, LPFX, Pair-SFT `W`/`FINAL`, and eval NAME). Make the data path an env variable in a78p/a78q (or use the a141 copies, which already take `PUB_DATA`/`LPFX`). Before launch, run a collision check: list every lineage dir, keep dir, merged dir and eval dir that the planned commands would touch; all must be absent.

**C2. The default B data builder is our own pipeline again (model-scored cut point and look-ahead).**
The old builder (`a77_dapo.sh` prep → `mc.pool --commit_scores`) cuts at the first box with `commit_weight ≥ .5` from `mc.shift_check --boxes` (a model forward) and vetoes boxes with `intermediate_box` (`mc/pool.py` L137–167). `intermediate_box` reads the 600 characters **after** the box for meta talk (`mc/probe.py` L65–69). So the cut point depends on our internal-signal scorer and on whether the base model later re-checked. Rows whose boxes all fail are dropped. This is the same class of problem that caused the relaunch.
Fix: cut with `mc.pool.first_box_cut(text, tok)` only (first `\boxed{}`, pushed to the token end, `mc/pool.py` L78–86). No commit score, no veto, no screening, no hedge balance, no route. If you want to skip clearly intermediate boxes, use a rule that reads only text up to the end of the box line, and write the rule in the prereg before generation.

**C3. Sampling is with replacement whenever a weight column exists.**
`mc/trainer.py` L230–249: if `extra_info[PFX_WEIGHT_KEY]` exists, the sampler is `WeightedRandomSampler(..., replacement=True)`. 3,200 draws from 3,200 rows with replacement see only about 63% of the problems, and some twice. The default key is `weight` (`mc/run.sh` L183), and `pfx_commit_records` writes `weight` (`mc/pool.py` L170). With no such key on any row the function returns None (L240–241) and verl uses a seeded `RandomSampler` without replacement (verl09 `create_rl_sampler`).
Fix: the new parquet must have **no** `weight` and no `sample_weight` key (flat or in `extra_info`). Remove `PFX_WEIGHT_KEY=sample_weight` from a78p L29 / a78q L27 / a141_q8 L35 or leave it, but verify in the step-0 log that the line `[MC] PFX 표집 무게` does **not** appear. Add the check to the go/no-go list.

**C4. The break guard is not log-only in code.**
`mc/train_hook.py` L79–108 and L275–281: when the recent 3-step `pfx_break_right_live` mean is above `PFX_GUARD_ABS`, training aborts (`MCAbort`, rc 75). a78p L17 and a78q L13 set `PFX_GUARD_ABS=0.12`. B s5 was stopped this way at step 5 (ledger L2830–2832). The 10-30 rule is "log only" (`PFX_GUARD_ABS=9`, L2844); only `a141_q8_train.sh` L18–19 has 9.
a78p also has a second B-only stop rule: cut > `CUT_MAX` (192 of 256) for 3 steps after step 20 → rc 75 (L65–73). The header (L2) and the message (L70) say 50%/128, the code says 192. GRPO+prefix (a78q) has no such rule.
Fix: set `PFX_GUARD_ABS=9` for B and GRPO+prefix. Make the cut rule log-only, or apply the same rule to every method and pre-register what is reported when a run stops (last kept checkpoint, marked). Keep the teacher-OOM guard (L104–107); it protects against a silently disabled teacher.

**C5. a78p defaults to the routing teacher.**
a78p L17 `PFX_TEACHER_CTX=${TCTX:-route}`. With route, `mc/train_hook.py` L214 needs a `route_blind` column (hedge-derived, from the old pipeline). Fix: `TCTX=blind` must be set (or change the default), and `BN` (blind gold note) must be unset. The new data must not contain `route_blind`, so a forgotten TCTX fails loudly — good; keep it that way.

### Major (fix or disclose before launch)

**M1. Data recipe is under-specified and the current dedupe/contamination rule is weak.**
- Dedupe: `a77_dapo.py` L30–33 dedupes by `key()` = first 80 non-space characters. This merges 143 groups of different problems with different golds and does not remove near-duplicates. 7 exact prompts carry 2+ golds.
- Contamination: `key()` finds 13 MATH-500 matches; 13-gram Jaccard finds 22 (10 same gold). No match with AIME24/25/HMMT25.
- Chinese: 18.9% of problems are Chinese. `a77_dapo.py` keeps them. Our system prompt, eval sets, and analysis regexes (hedge, meta talk, Four Habits) are English. Cross-language duplicates cannot be caught by text dedupe.
- Order of operations in the plan ("sample 3,200, then dedupe and remove overlap") gives fewer than 3,200 rows.

Fix, in this order (write it in the prereg first):
1. Strip DAPO head/tail (`a77_dapo.py` L10–11).
2. Normalize text (overlap_1029 rule), dedupe exact; drop every problem whose duplicates disagree on gold.
3. Drop near-duplicate clusters inside DAPO (13-gram Jaccard ≥ .5, keep one).
4. Drop problems with J ≥ .5 (any gold) or exact match against AIME24, AIME25, HMMT25, MATH-500, MATH L5 800, hdev_all, MMLU-Pro (and AIME26/HMMT26 if added, see M9).
5. Keep the rule-based filters only if stated: multi-part (`multi()`), gold ≤ 40 chars, problem ≤ 2,500 chars.
6. Decide Chinese once: I recommend dropping CJK (same as the common English subset, 14,116 problems), because prompt, eval and analysis are English. Keeping it is also defensible (RLRT trains on the full set) but then say so.
7. Then sample exactly 3,200 with a fixed seed. Save the uid list and a SHA-256 of it. Log the count after each step.

**M2. Response budget asymmetry and the no-box rows.**
- B and GRPO+prefix: continuation cap 7,168 (a78p L14), with a prefix of mean ≈ 5.7k tokens in the prompt. Public baselines: 12,288 generated tokens (a130 L74).
- On the old data, 44–47% of B continuations hit 7,168 (ledger L2859). Each truncated row gets −0.5, and after a right first answer its advantage is ×2 (`train_hook.py` L177–178, L232–236: `r <= 0` includes truncated rows).
- Rows without a prefix (no box in the first attempt) are plain GRPO rows (`cls="none"`, L168) with only 7,168 tokens, against 12,288 for the GRPO baselines. These are the hardest problems: the base model did not box an answer within the attempt budget.

Fix (choose one and pre-register):
- (a) Same generated budget for all: B/GRPO+prefix `RESP_LEN=12288`, `MAX_PROMPT` = measured max + 64. Cleanest; costs about 1.5× time per B step.
- (b) Keep 7,168 and call it "matched total trajectory" (prefix + continuation ≈ 12.3k). Then report the no-prefix share and the truncation rate per method, and show B results split by row type (prefix / no prefix).
In both cases: generate the first attempt with a stated cap (I suggest the same 12,288 as the RL response cap), and set `MAX_PROMPT` ≥ max(problem + prefix) so that `check_prompt_lengths` (`mc/trainer.py` L55–75) passes without dropping rows.

**M3. The no-box rows: what is cleanest.**
The code already does the clean thing: when `prefix == ""`, `cls = "none"` (`train_hook.py` L168), the row is excluded from the teacher (`sd`, L215), from the break penalty (L234), and gets plain GRPO reward with the same truncation and repeat shaping. Keep that. Do not apply the blind teacher to these rows: with no prefix the blind context equals the student context, so the term becomes a plain top-32 KL to the initial model (a different regularizer, not the method). Do not resample until a box appears (selection).
The builder must still write every column with a non-null value on these rows: `col()` fails when an `extra_info` value is None and no flat column exists (`mc/trainer.py` L106–118). Use `prefix=""`, `first_answer=""`, `first_wrong=False`, `pfx_id="<uid>:0:none"`.
Report the no-box share per model; for 1.7B it can be large.

**M4. Reward functions are not the same function.**
- Public stack: `a130_reward.py` L9–11 → `grade_math(full response, gold)`. `grade_math` (`mc/grade.py` L179–237) first calls math_verify on the whole text, which also extracts an unboxed last expression.
- mc stack (B, GRPO+prefix, mc-GRPO): `mc/probe.py` L87–91 → `grade_answer(boxed_answer(prefix + continuation))`: last `\boxed{}` only. A continuation without a box keeps the prefix answer. Truncation → −0.5.
Fix: use one function for both stacks (for example `grade_answer(boxed_answer(text) or "", gold)` in `a130_reward.py`, which matches the eval prompt "End your response … in \boxed{}"), or measure and report the disagreement rate on the step-1 rollouts of each stack. Eval uses `grade_math` (`mc/eval.py` L56) for all methods, which is fine.

**M5. Shaping asymmetry (−0.5 truncation, ×2 break, −0.25 repeat) between our stack and the public baselines.**
B and GRPO+prefix get it (a78p L22/L29, a78q L15/L27); public GRPO/RLRT/RLSD/SDPO do not; the 8B "GRPO" (`a141_q8_train.sh` L6, mc stack) has truncation reward 0, not −0.5.
This is a confound for "B vs public baselines" but not for "B vs GRPO+prefix" (the teacher contrast).
Fix: (1) Make "B − GRPO+prefix" the primary contrast. (2) Add one mc-stack GRPO without prefix with the same shaping and the same budget (the code supports all-empty prefixes, `cls="none"`), for each model; then the ladder public GRPO → shaped GRPO → GRPO+prefix → B separates shaping, prefix and teacher. (3) Use one GRPO implementation for all three models: today 4B/1.7B use public code and 8B uses mc (`a141_q8_train.sh` MODE=grpo). (4) State the shaping in the Table 1 caption.

**M6. Same problems, same order: not guaranteed across stacks.**
Both stacks use a seeded torchdata `RandomSampler` (verl09 `verl/trainer/ppo/utils.py` L151–166; vendored `main_ppo.py` L447–454; `mc/run.sh` L146 `++data.seed=SEED`, a130 L73 `data.seed=$SEED`). The permutation is the same only if the row order of both parquets is the same and both torch versions (2.11 vs 2.9.1) give the same `randperm`. The public stack also has `filter_overlong_prompts: True` (`user.yaml` L13): one row over 2,048 tokens is dropped silently, which gives 99 full batches and starts a second epoch.
Order does not change the expected result much, but intermediate checkpoints (20/40/60) see different problem subsets if orders differ, and paired comparisons lose their pairing.
Fix: write one pre-shuffled parquet order (fixed seed) and set `data.shuffle=False` in both stacks (one Hydra override each; `mc/run.sh` has no pass-through today, so this is a small launcher edit), or prove equality by dumping step-1..3 problem uids from both stacks in the smokes. Assert max prompt tokens ≤ 2,048 for the public parquet and exactly 3,200 rows / 100 batches in all stacks.

**M7. Pair-SFT budget and pair source are not defined for the new data.**
- `a84_sft_data.py` L35–38 matched 120 updates to the old 60-step RL; `a134` uses 3.51 epochs derived from that. Neither applies to 100 steps on 3,200 problems.
- Pairs need a wrong-first prefix and a correct independent solution, so Pair-SFT trains only on problems with 1–3 correct of 4: it uses 4 samples per problem, B uses 1.
Fix: pre-register one rule: either (a) pair = **B's own prefix** (attempt 1, if wrong) + bridge + a correct solution from attempts 2–4 (same prefixes as B; cleanest), or (b) any of the 4 attempts. Budget: one rule, fixed before results: optimizer updates = RL updates (100 steps × 2 mini-batches = 200), or training tokens matched to the RL runs; keep bs 64, lr 1e-5. Count all 4 attempts as Pair-SFT data cost.

**M8. RLRT/SDPO settings that differ from the published protocol.**
- SDPO lr 1e-6 (a130 L76 for all arms). SDPO paper, RLSD and RLRT all used 1e-5 for SDPO (`2605.10781.txt` L1110). Our SDPO runs fell below base (.362, .324). Fix: SDPO-EMA at 1e-5 as the main row (or both lr).
- RLRT ε for Qwen3-8B: RLRT calls Qwen3-8B "thinking-tuned" and uses ε 0.2 for it (L453, L1124); the plan uses 0.5 for every model. Qwen3-1.7B is the same hybrid family. Fix: ε .2 for 8B and 1.7B (or state why .5), decay 30 as in RLRT.
- GRPO std-norm: RLRT disables it for GRPO (L1075 area, Table 5); we keep it on (a130 L77). Disclose.
- Response 12,288 vs 20,480; batch 32 vs 256 prompts; no rollout IS; constant lr, no warmup. Already in `baselines_config_1029.md` §2; repeat in the appendix table.
- Use the right arms: `sdpo_ema` (EMA .05) and `rlsd_paper` (paper text, sync every 10). The plain `sdpo`/`rlsd` arms keep the old frozen/live teachers (a130 L25–28). RLRT teacher = live shared policy (10-30 correction), as published. SDPO-EMA resume and resume OOM were fixed and tested (ledger 18:2x–18:28).

**M9. Test-informed development and contamination of the test sets.**
All B knobs (blind on all rows, λ 1→.25 at step 10, top-32, 7,168, −0.5, ×2, −.25, lr 1e-6) were chosen while looking at AIME24/25/HMMT25 (see `icml_audit_1030.md` C1). The relaunch fixes the training-data problem but not this one. AIME24/25/HMMT25 also predate Qwen3-2507.
Fix: freeze all knobs now in the prereg; for 1.7B and 8B nothing was tuned, so say that they are out-of-sample models. Add AIME 2026 and HMMT Feb 2026 (RLRT reports them, `2605.10781.txt` L425–430) as untouched confirmatory sets (needs an approved HF download).

**M10. Statistics and the decision rule are not written yet.**
Seed 3 only. The paired bootstrap covers problem and sampling noise, not training-seed noise; B s5 vs s3 already behaved differently (guard abort). Fix, written before launch:
- Primary metric: mean avg@16 over the 90 AIME24/25/HMMT25 problems at **step 100** (no checkpoint selection; 20/40/60 are curves only).
- Primary contrasts: B − GRPO+prefix (teacher effect), B − best public baseline, per model. Paired bootstrap over problems (10k), 95% CI; "win" = lower bound > 0. Report all other cells without a win claim, or use Holm over the pre-listed contrasts.
- Seeds: 3 seeds (3, 5, 7) at least for 4B B and 4B GRPO+prefix; report seed spread next to the CI.
- 1.7B: competition accuracy is near the floor (base .076, ledger L2859). Pre-register MATH-500 + MATH L5 (+ AMC23, which RLRT reports) as the 1.7B co-primary, or accept that 1.7B is descriptive only.

**M11. Compute accounting must include what each method pays.**
- B: 1 base attempt per problem (whole attempt is generated, not only up to the box), prefix prefill and training forward on prompt+prefix each step, the frozen-teacher forward (top-32), the ref model load.
- Pair-SFT: 4 base attempts per problem + SFT tokens.
- GRPO+prefix: same 1 attempt + prefix cost, no teacher.
- Public: rollouts; RLRT/SDPO/RLSD teacher forwards.
- The 3 extra attempts for pass-rate analysis are not a training cost if no method reads them (B must not).
Report FLOPs (formula of `compute_lit_1029.md`) as primary, measured GPU-hours as secondary. GPU-hours across stacks are not comparable as is (verl 0.7 with chunked CPU Adam vs verl 0.9 with offload; different memory tricks), so say so.

**M12. Feasibility and storage.**
- Time: B 4B = 62–67 min per step on one H100 (ledger L2859) → about 4.5 days per 100-step run. 8B on one GPU with offload is untested and is probably 2× or more (9+ days per run, 5 runs).
- Storage: `/hdd_data` is at 72% (2.9 TB free on 9.8 TB). The queue's 85% guard leaves about 1.4 TB. Rough need: 4B ≈ 140 GB/run (4 kept fp32 weights + latest with optimizer + 4 merged), 8B ≈ 300 GB/run → 18 runs ≈ 2.3 TB. Old curated lineages hold 1.8 TB checkpoints + 1.1 TB models.
- Root disk `/` is at 80% (154/194 GB). The public stack puts `TMPDIR` in `/dev/shm` (RAM; fine) but check `/` before each launch (CLAUDE.md rule).
Fix: user-approved deletion list of old curated checkpoints/merged models before launch; 2-step + resume smoke for every 8B arm with the longest rows; decide 1 vs 2 GPUs for 8B (`a141_q8_train.sh` defaults `N_GPUS=2`, the plan says 1; `N_GPUS` is in `RUN_ENV`, so do not switch mid-run).

### Minor

- m1. The new data may behave differently from the old data for B: the old set was screened (0<p<1) and hedge-balanced with 39% wrong first answers; a random DAPO set for 4B will have mostly right first answers. The blind teacher acts on every prefixed row (also on all-correct groups), so the right-first rows get pulled toward a context that re-solves. Pre-register that no knob is re-tuned; watch break rate in the log (guard log-only).
- m2. Base 4B AIME24 .596 vs RLRT 64.4 for the same model and knobs (`2605.10781.txt` L990). Add one base row with the Qwen-recommended user prompt ("Please reason step by step, and put your final answer within \boxed{}.") to show the gap is the prompt/grader. For 8B non-thinking, compare our base to RLRT's "Qwen3-8B (Thinking off)" row (25.2 / 20.0, L442), not to its trained thinking numbers.
- m3. MMLU-Pro is the only non-math set and it contains a math category. Report MMLU-Pro without its math category; GPQA-Diamond is the common extra OOD set if time allows.
- m4. Analysis: (a) Four Habits judge — Haiku finished 65% before the API balance ran out (ledger 10:45). Judge all methods with one judge on the same sampled rows, blind to method. If a local judge is used, report agreement with Haiku on the overlap. (b) Entropy and efficiency "from logs" are not comparable across stacks or across methods (B logs continuation tokens after a prefix; others log full solutions). Use re-scored entropy on one fixed text set (same-text PMI/entropy). (c) Injection test must use problems outside the 3,200 training problems; state where the injected first attempts come from. (d) First-answer accuracy: count unboxed rows as wrong or give denominators.
- m5. B's prefix set is one random draw (one attempt per problem, one seed). RL seeds do not resample it. Say that seed spread does not cover prefix-sampling noise.
- m6. Batch 32 × 100 steps = 3,200 prompts, against RLRT's 25,600. Say this is a compute-limited regime; our GRPO is flat where RLRT's GRPO gains +5/+11 pp.
- m7. Non-thinking mode: `mc/context.py` L79–82, `mc/run.sh` L147 and a130 L74 all set `enable_thinking=false`; Qwen3-4B-Instruct-2507 ignores it, 1.7B/8B get an empty think block (ledger 10-28). Same in eval (`mc/rollout.py`). OK; state it.
- m8. a78p comment and message disagree with the code on the cut rule (L2/L70 "50%/128" vs `CUT_MAX` 192 at L68).
- m9. DAPO "k+m" rewrites: a model that boxes the original form (for example `3\sqrt{2}`) gets 0. This hits all methods the same way; mention it in the data section.

## 2. Answers to the eight questions

1. **Data.** Duplicates and Chinese problems are real (§0). a77 reads DAPO through `load_dataset` from the local cache, strips head/tail, dedupes by an 80-character key and does not drop Chinese (M1). Golds are integers; our grader parses them. Use 13-gram Jaccard for contamination (it finds 9 more MATH-500 near-duplicates than `key()`). The same 3,200 for 1.7B/8B is right and is what RLRT does (one corpus for all backbones); do not screen per model (screening = curation); report the per-model pass-rate and no-box share instead. One pass: guaranteed only with no weight column (C3), exactly 3,200 rows after all filters, no silent drop in the public stack (M6). Same order needs a pre-shuffled parquet with `shuffle=False` or a proof (M6).
2. **B's recipe.** Depends on old data through `TR` (C1), `TCTX` default route + `route_blind` (C5), `PFX_WEIGHT_KEY`/`weight` (C3), the guard 0.12 (C4) and the commit-score builder (C2). `FIRST_REF_PFX.json` only stores the guard baseline; harmless with guard 9. Builder must output: `data_source`, `prompt` (= `build_math_prompt(problem, "plain")`, checked at `mc/trainer.py` L60), `problem`, `gold`, `reward_model.ground_truth`, and `extra_info` with `problem`, `gold`, `label`(=gold), `problem_uid`, `problem_idx`, `pfx_id`, `prefix` ("" if none), `first_answer` ("" if none), `first_wrong`, plus provenance (`attempt_seed`, `n_prefix_tokens`, `has_prefix`). No `weight`, `sample_weight`, `route_blind`, hedge, `commit_weight`. No-box rows: M3. Prompt cap: M2. Shaping: M5. Prefix cost: M11.
3. **Baselines.** Format: `a141_pub_data.py` with `--src` = the B parquet gives the same problems in the same row order (`drop_duplicates` keeps order). Grader: not identical (M4). Caps 2,048/12,288 (check no row > 2,048). Teachers: use `sdpo_ema`, `rlsd_paper`, `rlrt` (M8). Resume: A130 fixes for optimizer OOM and EMA teacher load were tested (ledger 18:2x–18:28); prune keeps `data.pt` only in the latest step, which is enough. New lineage names are required (C1).
4. **Pair-SFT.** M7.
5. **Eval.** Protocol is identical across methods and models (`a117_full_eval.sh` L9: T .7, top-p .8, top-k 20, 38,912, seed 11; a120 k4). Base gap to RLRT: m2. 1.7B: M10. OOD: m3. Add AIME26/HMMT26 (M9). Names must be new (C1).
6. **Statistics and framing.** M10 and M9. Honest framing: "All method hyperparameters were fixed during development on a different, method-curated training set while looking at AIME24/25 and HMMT25. For the reported runs we replaced the training set with a pre-specified random sample of DAPO-Math-17k, chosen and frozen before any run, and we did not change any hyperparameter afterwards. 1.7B and 8B were never used for tuning. We add AIME26/HMMT26 as untouched test sets." Keep the old curated results out of the main table (appendix "development runs", labelled).
7. **Compute.** M11.
8. **Other.** 8B on 1 GPU (M12), lr not tuned per method (M8; SDPO is the one that matters), batch 32 vs 256 (m6), non-thinking vs RLRT's thinking 8B (m2, M8 ε).

## 3. Go / no-go checklist (all must be "yes" before the first launch)

Data
- [ ] Prereg entry written (data rule M1, budget choice M2, no-box rule M3, decision rule M10, Pair-SFT rule M7, compute rule M11) before any generation.
- [ ] Clean pool built in the M1 order; exactly 3,200 problems sampled with a fixed seed; uid list + hash saved; counts logged per filter step.
- [ ] 13-gram overlap = 0 against all eval sets (incl. MATH L5, hdev, MMLU-Pro); CJK decision recorded.
- [ ] B parquet built with `first_box_cut` only (no commit score, no veto, no screening, no weights, no route/hedge columns); no null values in required columns; `check_prompt_lengths` passes; max prompt+prefix logged and `MAX_PROMPT` set from it.
- [ ] Public parquet built from the same uid list, same order; max prompt ≤ 2,048; 3,200 rows.

Launchers
- [ ] New namespace everywhere; collision check shows no existing lineage/keep/merged/eval path.
- [ ] Data path is an argument in every launcher (a78p, a78q, a130/a141, Pair-SFT, 8B).
- [ ] `TCTX=blind`, `BN` unset, `PFX_GUARD_ABS=9` (B and GRPO+prefix), cut stop rule log-only or symmetric.
- [ ] One reward function across stacks (or measured disagreement reported) (M4).
- [ ] Same order: `shuffle=False` + pre-shuffled parquet, or uid dump equal at steps 1–3 in both stacks.
- [ ] Arms: `sdpo_ema` (lr decided, M8), `rlsd_paper`, `rlrt` (ε per model decided), GRPO one implementation for all models, shaped mc-GRPO row added (M5).
- [ ] Response budget decision (M2) applied to B and GRPO+prefix identically.

Smoke (2 steps + resume, each model, longest rows)
- [ ] B, GRPO+prefix, mc-GRPO, public GRPO/RLRT/RLSD-paper/SDPO-EMA, Pair-SFT: finite loss; log shows no `PFX 표집 무게` line; teacher rows > 0 for B and 0 for GRPO+prefix; no teacher OOM; step-1 uids match across stacks; merge + eval loader works.
- [ ] 8B: memory and step time measured; 1 vs 2 GPU decided.

Resources
- [ ] `/hdd_data` headroom ≥ planned need (deletion list approved by the user); `df -h /` checked.
- [ ] Eval plan: step 100 primary, 20/40/60 curves only; AIME26/HMMT26 download approved or explicitly dropped.

No-go if any of C1–C5 is open. M1–M12 can be closed by a fix or by a written disclosure in the prereg, but M1, M2, M4, M6 should be fixed, not disclosed.
