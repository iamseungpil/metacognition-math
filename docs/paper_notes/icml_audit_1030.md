# ICML audit of the draft (Docs TEz9Y5…, rev 340), 2026-10-30

Read-only pass. Nothing was run, edited or queued.
Sources read:
- Draft: whole doc via the docs MCP (rev 340, about 23.7k characters of text, 3 media, 3 tables). There is no appendix in the doc.
- Notes: `baselines_config_1029.md` (incl. §9 and the 10-30 correction), `icml_review_1029.md`, `overlap_1029.md`, `compute_lit_1029.md`, `related_blind_teacher_1028.md`, `related_selfdistill_1021.md`. `methods_equations_1030.md` and `behaviour_1030.md` do not exist.
- Ledger: `docs/RESULTS_cd9.md` lines 2787–2848 (10-26 to 10-30).
- Data: `paper/figures/data_behaviour_1030.json`, `data_behavior.json`, `data_entropy.json`.
- Code and launchers: `mc/train_hook.py` 195–231, `mc/ref_worker.py` 60–82, `u_checks_0925/a78p_tdecay_long.sh`, `a78m_tdecay_var.sh`, `a78q_hedgeC_long.sh`, data `mc_pfx_hedge_route.parquet`.
- Paper texts: `/hdd_data/seungpil/tmp/pubpapers/{2601.20802,2604.03128,2605.10781,2506.14758}.txt`. No OPSD or E²-OPSD text is local, and the notes do not mention E²-OPSD.

---

## 1. Baseline papers: models, seeds, error bars, steps, evaluation

| Paper | Base models | Seeds / error bars | Training length | Evaluation |
|---|---|---|---|---|
| SDPO 2601.20802 | Qwen3-8B and Olmo3-7B-Instruct (L421–422, Table 12 L2636). Scaling: Qwen3 0.6B–8B (L548, L582) and Qwen2.5-Instruct 1.5B–7B (L607–609). No competition-math task: science QA, tool use, LCBv6 (L415–419, L540–546). | **3 seeds**, std or standard error everywhere (L72, L387, L585, L695, L872, Table 9 L2436). Test-time study: 5 seeds (L968, L1021). | Measured by wall-clock time (best avg@16 within 1 h / 5 h, L444, L2252) or by step 80 (L582, L2436). Hyperparameters were tuned on 5 h accuracy (L446–447). | avg@16, T 0.6, top-p 0.95, response 8,192 (Table 12 L2640–2652). LCB: avg over 4 rollouts (L549). lr 1e-5 and EMA 0.05 in the no-feedback setting (L2659, L2657). |
| RLSD 2604.03128 | Qwen3-VL-8B-Instruct only, multimodal (L563). Other families "will be included" (L734). | **None.** No seeds, no ±, no intervals (one hit for "standard deviation" is the GRPO formula, L141). | 200 steps (L46, L635); 100-step leakage plots (L339). | "Accuracy (%)" on 5 visual benchmarks (L561–562), response cap 4,096 in training and evaluation (L593–595). k not stated. SDPO and OPSD were run at lr 1e-5 "following their original implementations" (L596–598). Teacher synced every 10 steps (L601–602). |
| RLRT 2605.10781 | Qwen3-4B-Base, Qwen3-8B-Base, **Qwen3-4B-Instruct(-2507)**, Qwen3-8B thinking (L450–453, footnote L1137). | **None.** 0 mentions of seed, ± or standard error in the text. | 100 steps (Fig. 1 axis L52, L483). Batch 256 prompts × 8, mini-batch 128, response 20,480 (L459–461, Table 5 L1082–). | avg@16 and pass@16 on AIME24/25/26, HMMT26, AMC23, MATH-500 (L425–426); max 38,912 tokens, T 0.7, top-p 0.8, top-k 20 (L1131–1133). SDPO lr 1e-5, EMA 0.0 (Table 5). Their 4B-Instruct base row: AIME24 64.4, AIME25 47.3; their GRPO: 69.4 / 58.3; their SDPO: 53.1 / 37.1; their RLSD: 61.5 / 51.9 (Table 3 L983–992). |
| Entropy bonus 2506.14758 | Qwen2.5-Base-7B and Qwen2.5-Math-Base-7B (L415–416); Llama tried and dropped (L417–420). | **None** (no seeds or ±). | About 2,000 steps (L523–532), 512 prompts per step, mini-batch 32 (L1065–1070). | Pass@1 averaged over several samples, T 0.6, top-p 0.95, 8K tokens (L434–437); unbiased pass@k (L440). α 0.4, κ 2 for GRPO (L430–431). |
| OPSD 2601.18734 | Text not local. RLRT says OPSD uses ground-truth solutions from an external dataset and a student with thinking off and a teacher with thinking on (2605.10781 L453–456). | Unknown (not read). | Unknown. | Unknown. |

**What is standard and whether one seed is defensible.** The closest papers (RLRT, RLSD, the entropy bonus) report one run per cell with no error bars. Only SDPO uses 3 seeds with std or standard error. RLRT, our main protocol source, also uses 100 steps and the same evaluation knobs (38,912 tokens, T 0.7, avg@16). So "one seed plus a paired bootstrap over problems" is at the community floor and is defensible as a minimum, but only if we say what it covers. The bootstrap covers sampling and problem noise (90 problems, about 1.1 pp per problem). It does not cover training-seed noise. Our own data show that seed noise is not small. The routing variant gave .540 and .524 on seeds 3 and 5. B seed 5 hit the break guard at step 5 (ledger L2830–2832), and B seed 3 did not. Reviewers will ask four things:
- 3 seeds at least for B and for the strongest same-pipeline control (GRPO + fixed prefix), with the seed spread shown.
- Why our batch is 32 prompts when RLRT's is 256, given that RLRT's GRPO raises the same model by +5.0 / +11.0 pp on AIME24/25 while our 20-step GRPO does not move it (.453).
- Why our base AIME24 is .596 when RLRT reports 64.4 for the same model and the same evaluation knobs (likely the prompt and grader; this must be explained).
- Why SDPO runs at lr 1e-6 when SDPO, RLSD and RLRT all used 1e-5 for SDPO.

---

## 2. Section-by-section audit of the draft (rev 340) against current method B and the current plan

Legend: OK = present and correct · STALE = describes an old variant or old plan · MISSING · OVER = claim stronger than evidence.

### Title and abstract
- OVER: the title says "Pitfall을 해결하는". The evidence: restating rate 74% (B) against 88% (base), fix|W .061 against .058 (`data_behavior.json` ours/base). The gain is in the first answer, which §5 states.
- STALE number: "AIME24·AIME25·HMMT25 평균에서 … GRPO보다 10.3%p". Ledger 10-30 (L2818–2828) and `data_behaviour_1030.json` give B s3 = .727/.579/.367 = **.558**, not .556 (and Table 1 prints .721/.581). Against the two-seed GRPO mean .453 the gap is +10.5 pp. Against the same-seed GRPO + prefix (hedgeC s3, .449) it is **+10.8 pp [+7.2, +14.8]** (bootstrap in `data_behaviour_1030.json`). Use the same-seed paired number with its interval.
- OVER: "학생이 첫 시도에 기대어 확신한 자리를 골라 평평하게 만들 것으로 예상한다(selective flattening)". The a132 PMI map (L2834–2838) shows Spearman(PMI, ΔH) = .40. ΔH is +.666 in the top PMI decile and **+.501 in the bottom decile**, and +.193 inside the first attempt. Flattening is graded by PMI, on top of a large flattening everywhere. Write "flattening that grows with PMI", not "selective".
- OVER: "모든 행에서 교사는 … 첫 시도는 보지 못한다". True for the context. But the continuation that the teacher reads restates the first answer in 74% of re-checks (B), so the teacher often sees X anyway. Blinding is partial. Say so in §3.3.
- OK: "pass@16은 GRPO보다 낮아지지 않았다" (.7444 for both, `data_behavior.json`).
- The entropy endpoints ".26에서 .53" are single noisy steps (`data_entropy.json` ours_s3: step 1 .264, step 2 .179). Use window means (steps 1–5 against 16–20).

### §1 Introduction
- OK: the 88% / 25% / 79% numbers are confirmed for the base model (`icml_review_1029.md` L138).
- OVER: "새로 계산하는 토큰은 … 거의 건드려지지 않는다". This holds for the signal at step 0 only. The measured change in the bottom PMI decile is 75% of the top decile's.
- STALE: "20스텝 예비 비교 … .556" and seed 3 (see the abstract).
- MISSING: the contribution list does not mention the unblinded-teacher control (.444, ledger L2818). That control is now the best evidence that "blinding matters".

### §2 Related work
- Mostly OK. Citations were checked in round 2 (`icml_review_1029.md` L87–91). The SDPO 44.5 → 48.3 ablation matches 2601.20802 L859–862.
- MISSING: prefix-conditioned RL, which is the closest prior work to our fixed-prefix training: PrefixRL 2601.18795, Prefix-RFT 2507.01679, Off-Context GRPO 2607.19313 (`related_selfdistill_1021.md` L246–253). A reviewer will cite PrefixRL against §3.1.
- STALE: "엔트로피만 맞춘 GRPO로 같은 이득이 나오는지는 4.2에서 잰다". This entropy-matched GRPO is not in the current plan. Run it or remove the promise.

### §3 Method
- §3.1 OK on the reward shaping. Truncation gives −0.5, a broken correct first answer gives ×2, and repeated checks give −0.25 (`a78p_tdecay_long.sh`: `PFX_TRUNC_R=-0.5 PFX_BREAK_W=2 PFX_REP=0.25`). MISSING:
  - The shaping applies to B and to GRPO + prefix (`a78q_hedgeC_long.sh` L13–28), **not to the public-code baselines**.
  - Sampling is with replacement by `sample_weight`. Rows with a wrong first answer are 39% of the rows (470/1,190) but get 53% of the sampling mass. I measured this on `mc_pfx_hedge_route.parquet`.
  - The prompt holds a fixed prefix of about 5.7k tokens (MAX_PROMPT 9000).
- §3.2 OK: blind on every row; λ = 1 for steps 1–10, then 0.25. I checked the code: `PFX_DISTILL=0.5` only switches the top-K path on. `pfx_opsd` does not take β, and the loss scale is `PFX_OPSD_COEF` (default 1, 0.25 in stage B; `ref_worker.py` L79, `train_hook.py` L199–226). So "0.5×1 then ×0.25" in the brief does not match the code; the draft's "1 → 0.25" does. Please confirm.
- §3.2 MISSING:
  - The teacher's KL window starts at k, the first "\n\n" in the continuation (`tctx_k`, `train_hook.py` L308).
  - The teacher reads problem + continuation with no system or first-attempt text.
  - The top-32 term is Σ_{v∈top32(T)} p̂_T(v) [log p̂_T(v) − log p_S(v)], with the full-softmax student. That gives the gradient p_S − p̂_T stated in §3.3. Write this exactly.
- §3.2 STALE: "라우팅 변형도 시험했고, … 표 2에 싣는다" is fine. But the sentence "교사가 학생보다 더 가진 것은 없고, 모자란 것만 있다" ignores that the continuation can contain X (see the abstract).
- §3.3 OK as theory: the −PMI identity at θ = θ₀, the drift term, the forward-KL gradient, and H(Y|c) ≥ E H(Y|c,u) given only as a motivation. MISSING: an alternative explanation. A teacher that reads a continuation without its start is in an incoherent, out-of-distribution context, so it can be flat for reasons other than "the token used u". The unblinded control does not separate these two. A shuffled-u placebo does: the teacher sees the problem plus another rollout's first attempt (`PFX_OPSD_SHUF` already exists, `mc/trainer.py` L32).

### §4 Setup paragraphs (before 4.1)
- STALE, several points:
  - "교사가 있는 방법은 모두 학습 전 모델을 얼려 교사로 쓰고" is wrong. SDPO uses EMA 0.05. RLSD-paper uses a separate teacher synced every 10 steps. RLRT uses the live shared policy (`baselines_config_1029.md` §9 and the 10-30 correction).
  - "시드는 3, 5, 7" is wrong; the plan is seed 3 only.
  - "응답 12,288 토큰" for all methods is wrong; B uses 7,168.
  - OPSD and GRPO + EB are listed as baselines but are not in the current plan.
  - GRPO + fixed prefix (no teacher) is the key same-pipeline control and is missing from the list.
- MISSING: "공개 방법은 저자들의 공개 코드로 돌린다" should also list the deviations (lr, teacher update, data, grader, no rollout IS, std-norm on for all; `baselines_config_1029.md` §2).

### §4.1 Table 1
- STALE rows: OPSD, GRPO + entropy bonus. MISSING rows: GRPO + fixed prefix, RLSD (paper setting), SDPO-EMA. "Pair-SFT (같은 데이터)" is fine.
- STALE caption: "세 시드 평균", "교사는 모두 얼린 학습 전 모델".
- STALE numbers: B .721/.581/.367/.556 → .727/.579/.367/.558. MMLU-Pro and others are k = 4 and should be labelled as such per cell.
- The preliminary block mixes a two-seed GRPO with a one-seed B. Add the same-seed hedgeC s3 row (.449) and the CI.
- MISSING columns: mean response tokens and truncation rate. B = 19.8k tokens and 6.7% truncation; GRPO + prefix = 6.3k and 0.1%; base = 9.2k and 9.8% (ledger L2822–2826). This is the largest uncontrolled difference in the table (see §3, C2).

### §4.2 What produces the effect
- MISSING results that already exist:
  - Unblinded frozen teacher (TdecayS s3) .444. B − S = +.114 [+.078, +.153], 41 wins / 5 losses (ledger L2818–2828).
  - B + gold note (f_TdecayEB) .522; routing + gold (f_TdecayE) .492 (`data_behavior.json` ours_blind_gold / ours_gold). Adding the answer to the blind teacher **lowered** accuracy (.522 < .558). This is direct evidence for "beats answer-informed teachers without answers", and it is not in the draft.
  - The PMI map (a132): the selectivity paragraph still says 【진행 중】.
- OVER: "넓힘은 PMI가 높은 묶음에 몰려야" set as the test. The result shows grading, not concentration; restate the prediction as "monotone in PMI", which passes (ρ = .40).
- Caveat to add: a132 measures each run on its own answers. B's answers are about 3× longer and loop more, so the token populations differ. The same-text measurement is pending. (The ledger says a133 is the injection test, not a same-text comparison.)
- STALE: Figure 1 caption ("OPSD와 RLSD 막대는 … 이전 구현", "Pair-SFT … 다른 데이터로 만든 예비 판").
- Compute: 3.43e18 for B s3 is not in `compute_lit_1029.md` (that note has 3.39 for the routing variant, two seeds). Recompute for B, for 100 steps, and for the baselines at 12,288 tokens. Add evaluation tokens: B spends 2–3× more tokens per test answer.
- Table 2: fill "가리지 않은 얼린 교사" (.444), "제안 + 정답 쪽지" (.522) and "라우팅 + 정답 쪽지" (.492). Remove "엔트로피를 맞춘 GRPO" unless it is queued. Add a length-forced GRPO row (a136 budget forcing, pending).

### §4.3 Behaviour
- OK: restate 74% (443 re-checks) against 88% (394), with the honest reading "일부만 줄었다". Add a CI; the n is small.
- MISSING: injection numbers that exist. Base follows .789 and fixes .122; GRPO + prefix .794 / .122 (ledger L2839–2841). B is pending. Put the two rows in Table 3 now.
- The first-answer accuracy .551 uses 1,389 of 1,440 rows (rows without a box are dropped); base uses 1,436 and GRPO 2,874/2,880. Count unboxed rows as wrong, or state the denominators.

### §4.4 Validity
- STALE: "주 비교는 세 시드로", "같은 응답 길이", "교사는 모두 얼린 학습 전 모델", "OPSD가 볼 참고 풀이의 출처는 【확정 전】".
- OK and important: it admits that the λ schedule was chosen on the test benchmarks. It is incomplete, though:
  - The method variant (blind on all rows, rather than routing) was chosen after test evaluation (.558 against .540).
  - The hedge-word data signal was found on AIME/HMMT base answers (ledger L2788).
  - The Gemma format test a138 uses AIME24 (ledger L2847).
- MISSING: the B-only break guard was active in the 20-step B runs; B s5 was aborted by it (L2830–2832) and re-run without it for the main table.

### §5 Discussion, §6 Conclusion
- §5 is honest about the gap between motivation and result. STALE: "증거는 … 예비 비교의 두 시드에 머문다", but B has one seed.
- §5 "메커니즘 … 아직 재지 않았다" is now outdated: a132 and TdecayS exist.
- §6 OVER: "어디서 덜 확신할지를 가르칠 수 있다" needs the PMI grading result and the placebo. Without them, say "flattens more where the first attempt was used, and also flattens elsewhere".

### Appendix
- MISSING entirely. §4.4 promises the teacher contexts. Also needed: a per-method hyperparameter table (from `baselines_config_1029.md` §2 and §9), data construction, prompts, compute table and the overlap check (`overlap_1029.md`).

---

## 3. Design, setting and theory gaps (ranked)

### Critical
**C1. Test-set-driven design.** Several choices were made after looking at AIME24/25 and HMMT25:
- the λ schedule (§4.4);
- the method variant: B was picked over routing after .558 against .540;
- the hedge signal that defines the training data (ledger L2788: "Base AIME/HMMT: hedged 46% of wrong vs 5% of right");
- the Gemma format test (a138 on AIME24 + MATH-500).

Fix:
- Freeze B now.
- Add an untouched test set that came out after the model release: AIME 2026 and HMMT Feb 2026. RLRT already uses AIME26/HMMT26 (2605.10781 L425–432). Qwen3-4B-Instruct-2507 came out after AIME25 and HMMT Feb 2025, so those two sets are also exposed to contamination.
- Move the Gemma format choice to hdev or MATH train.
- List all test-informed choices in §4.4.

**C2. Response length and test-time compute confound.** B answers are 19.8k tokens on average, against 6.3k for GRPO + prefix and 9.2k for the base model, with 6.7% truncation at 38,912 (ledger L2822–2826). The unblinded control (7.1k tokens, .444) and B + gold (21.8k tokens, .522) show that length alone does not explain the gain, but they do not rule it out.

Fix:
- Finish a136 (budget forcing for GRPO, MIN_TOK 20000).
- Re-score all runs at matched caps (12k and 20k; the a103 tool exists).
- Plot accuracy against mean evaluation tokens.
- Put the tokens column in Table 1.

**C3. Baseline fidelity and weak baselines.** Public-code SDPO gives .362 at both step 20 and step 60. RLSD (old arm, live teacher) gives .439. Both are below the base model (ledger L2828–2838). Specific problems:
- SDPO runs at lr 1e-6. SDPO Table 12 uses 1e-5 (L2659), and the RLSD and RLRT reproductions also used 1e-5 for SDPO (2604.03128 L596–598; 2605.10781 Table 5).
- Our base model scores AIME24 .596, but RLRT reports 64.4 for the same checkpoint and knobs.
- Our batch is 32 prompts; RLRT's is 256. RLRT's GRPO gains +5 / +11 pp on this model, while ours is flat at 20 steps.
- The RLSD source is a VL model with 4,096 tokens and 200 steps, so our text-math setting is out of domain for RLSD.

Fix:
- Run SDPO at its published lr (1e-5) as the main row, or show both learning rates.
- Report the base model under RLRT's exact prompt and grader.
- State that RLRT also saw SDPO and RLSD fall below the base on 4B-Instruct (53.1 and 61.5 against 64.4), so our drop is consistent with published results.
- Add one row that reproduces RLRT's GRPO trend at their batch size, even for 20 steps, to show the pipeline is not broken.

**C4. One seed and an instability signal.** The plan has seed 3 only. B s5 was aborted at step 5 by the break guard (break_right .121 > .12), and B s3 had single-step spikes of .18 / .15.

Fix:
- 3 seeds for B and GRPO + prefix at least; this is the paper's central contrast.
- Report the seed spread next to the bootstrap CI.
- Disclose the guard abort and that main-table runs log the guard without stopping.
- Say clearly that the bootstrap does not cover seed variance.

### Major
**M1. Treatment asymmetry between B and the public baselines.** B and GRPO + prefix share several advantages that the public-code baselines do not get:
- a curated, gold-filtered prefix from the base model's first attempt;
- 1,190 rows with `sample_weight`, which puts 53% of the mass on wrong-first rows;
- reward shaping (−0.5 / ×2 / −0.25);
- prefix-level groups for the advantage, which gives denser credit to post-answer tokens.

Fix: make GRPO + prefix the primary control in Table 1 at 100 steps, with the same seeds. Present the public baselines as the "published-recipe" rows. Either port the shaping and sampler to one public baseline (RLRT is the best candidate) or state the asymmetry in the caption.

**M2. Response cap asymmetry (7,168 against 12,288).** Part of this is by design: the prompt already holds about 5.7k prefix tokens, so the total context is about 12.9k. But the generated tokens per row differ a lot (about 2.7k against full solutions). Fix: report prompt and generated tokens per step for every method, and justify the cap in §4.

**M3. What "without answers" means.** B uses gold in four places:
- the reward;
- the problem filter (1–3 of 4 correct);
- the sampler weights (first_wrong);
- the break penalty.

Only the teacher context is answer-free. RLRT and SDPO use gold the same way, plus gold-selected siblings in the teacher. Fix: write "a teacher context with no answer, solution or sibling" everywhere. Use the B + gold result (.522 < .558) as the evidence that extra answer information does not help.

**M4. Mechanism claims go beyond the evidence.**
- "Selective" against graded flattening: ρ .40, bottom decile +.501.
- The measurement uses each run's own text.
- There is an OOD-teacher alternative (a teacher reading a headless continuation).
- The continuation leaks X.

Fix: same-text PMI × ΔH (score every model on one fixed set of base answers); shuffled-u placebo; random same-length span mask; rephrase as "PMI-graded flattening".

**M5. Teacher-update protocols differ.** B is frozen, SDPO uses EMA 0.05, RLSD-paper syncs every 10 steps, and RLRT uses the live policy. The draft says all teachers are frozen. Fix: correct the text and add a "teacher weights" column to Table 1. Optional: a B variant with a synced teacher.

**M6. 100 steps and long-run drift.** Quick evaluations showed routing flat (.600 → .592) while GRPO rose (.529 → .571) (ledger L2797). RLRT uses 100 steps but with 8× more prompts per step, so our 100 steps cover 3,200 prompts, about 3.6 passes over 893 problems. Fix: pre-register final-step reporting (done in §4.4), show the 10/20/40/60/100 curve for every method, and state the samples seen.

**M7. Compute and data accounting.**
- B's prefix data cost 1.64e18 FLOPs (`compute_lit_1029.md` L185–193) and is shared only with GRPO + prefix.
- The teacher forward adds 23–52% per step.
- Evaluation tokens are 2–3× higher for B.

Fix: one table with training FLOPs (including data generation), GPU-hours, and evaluation tokens per answer for all eight rows. Plot accuracy against cumulative FLOPs.

**M8. Contamination.** `overlap_1029.md` checks train against test text only. AIME24, AIME25 and HMMT Feb 2025 all predate the model release. Fix: AIME26 and HMMT26 (see C1). Keep the claim relative to the same starting model.

**M9. Gemma 4 E4B.**
- The format is changed (system turn against user turn; a138), and it was chosen on AIME24.
- The 893-problem filter (1–3 of 4 correct) and the hedge-balanced prefixes were built with Qwen and must be rebuilt for Gemma.
- E4B has about 4B effective but more raw parameters (per-layer embeddings), so the FLOP count needs a stated N.

Fix: build Gemma data with the same rules, choose the format on hdev, and use the same format for all three Gemma rows.

### Minor
- Number mismatches: .721/.581/.556 against .727/.579/.558; 10.3 pp against 10.5 (two-seed) and 10.8 (same seed).
- Denominators: first-answer accuracy on boxed rows only (1,389/1,440 for B).
- Entropy endpoints from single noisy steps; use window means.
- Write the top-32 loss exactly (the teacher is renormalized on its top-32, the student uses its full softmax).
- Write that λ = `PFX_OPSD_COEF` (1 → 0.25), and that the teacher window starts at k.
- The data was built for the routing variant (595 hedged + 595 non-hedged), but B does not route. Say why the data is still hedge-balanced, or show that B does not depend on it.
- Missing related work: PrefixRL, Prefix-RFT, Off-Context GRPO.
- No appendix, although §4.4 refers to one.
- Gemma "base, GRPO, B" has no CI plan.

---

## 4. Figure and table plan for §4

1. **Table 1 (4.1, main):** 8 rows: base, Pair-SFT, GRPO (public), GRPO + fixed prefix, SDPO-EMA, RLSD-paper, RLRT, B. Columns:
   - AIME24, AIME25, HMMT25, mean with the paired-bootstrap 95% CI against B;
   - mean evaluation tokens and truncation;
   - teacher context and teacher weights;
   - final step 100, number of seeds.

   Put the wide evaluation (MATH-500, L5, MMLU-Pro, k = 4) in a second small table or the appendix. Add AIME26 and HMMT26 if they are run.
2. **Figure (4.1):** the three-benchmark mean at 10/20/40/60/100 steps for every method. Two panels: x = training step, and x = cumulative training FLOPs (including data generation). This is the efficiency and long-run plot.
3. **Table 2 (4.2, causes, 20-step protocol, seed 3, CI against B):** GRPO + prefix .449 · unblinded frozen teacher .444 · routing .540 · B + gold .522 · routing + gold .492 · B .558 · length-forced GRPO (a136) · shuffled-u placebo (if run).
4. **Figure (4.2):** ΔH by PMI decile for GRPO + prefix, Pair-SFT and B (a132; later on the same text), with ρ printed. Next to it, training entropy as window means.
5. **Figure (4.2):** accuracy against mean evaluation tokens (matched-cap re-scores) for all rows, to answer C2.
6. **Figure and Table 3 (4.3):** first-answer against final accuracy with fix and break bars; restate rate with CI; injection table (base, GRPO + prefix, Pair-SFT, B: follow / fix).
7. **Table 4 (second model):** Gemma 4 E4B: base, GRPO + prefix (or public GRPO), B. Same columns and CI. Data and format rules stated in the caption.
8. **Appendix:** hyperparameters per method (published against run value), verbatim teacher contexts, compute table, data construction, overlap check.
