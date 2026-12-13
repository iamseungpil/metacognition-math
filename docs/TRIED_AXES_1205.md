# Tried axes for RLBT (audit 2026-12-05)

Purpose: one table of every knob that was varied for RLBT stage 1 (steps 1-20) or after step 20, so that no arm is proposed twice.
Read this before you propose an arm (lesson 12-05). Add a row when a new arm finishes.

Sources: `docs/RESULTS_cd9.md` (10-20 to end), `tasks/todo.md` (11-21 to 12-05), `docs/STATUS_1201.md`, `scripts/launch/VERSIONS.md`,
`scripts/exp/experiments.tsv`, `scratch/logs/screen_verdicts.tsv`, queue folders, and eval summaries
`scratch/eval/f_<NAME>_step<N>_<set>/summary.json`. Score table made for this audit (all runs, all steps):
`/hdd_data/seungpil/scratch/analysis/audit_1205/scores.tsv` (script `scores.py`, same folder).

Notation.
- **5-set** = mean of AIME24, AIME25, HMMT25, AIME26, HMMT26 (k=16, 38,912 tokens). **3c** = mean of the first three only (older runs have only these). **a3** = screen mean of AIME24/25/26.
- Steps are the run's own steps. "g40" = global step 40 (20 stage-1 steps + 20 more).
- Reference points: B0 (old best, seed 3) 5-set .563 at 20, .529 at 40, .506 at 60, .486 at 100. B0r (same command, 11-25) .548 / .555 / .547 at 20 for seeds 3/5/7 (a3 .659 / .667 / -). One checkpoint moves about ±1.5; the test 95% CI is about ±2.5.
- "7k" = continuation cap 7,168. "20k" = 20,480. "W20" family = cap 20k + weighted sampler. "−0.5" = old truncation reward −0.5 (B lineage), "0" = truncation reward 0 (B0 lineage).
- "not found" = no number in the ledger, todo, or summaries.

## A. Table

### A1. Teacher

| axis | values tried | run names | date | 5-set at 20 / later | verdict | confidence, confounds |
|---|---|---|---|---|---|---|
| What the teacher sees | blind (problem only) vs first attempt visible vs gold note vs none | B0 / TdecayS0, S0W20 / TdecayEB0, EB0W20 / Ctrl0, Ctrl0W20 | 10-30, 11-05, 11-11 | blind .563; sees attempt .463 (3c), S0W20 .451; gold note .519 (3c), EB0W20 .504 (40: .443); none .446, Ctrl0W20 .440 | Blind is the cause of the gain. Closed. | 1 seed each, but large gaps (+11 pts) with CIs above 0 |
| Placebo teacher | position shuffle (Bsh); teacher reads another problem of the batch (S1placebo) | rl_TdecayBsh; rl_S1placebo_s3_L20 | 10-29; queued 12-04 | Bsh: not found. S1placebo: pending (p101) | open | - |
| Note in teacher context | "Solve concisely… stop" (Tconcise, resume variant); hedge routing (teacher only on hedged rows, hedgeT) | Tconcise_s3; hedgeT_s3/s5 | 10-26 | Tconcise .506 (3c); hedgeT at 10: .528 / .500 (3c) | superseded by blind-on-all-rows | old −0.5 lineage, cap 7k |
| Teacher weight schedule (stage 1) | B0: 1.0 for steps 1-10 then .25; constant 1.0 (noD); linear 1→0 over 30 (main) or 20 (DEC20); ×3 (3.0 then .75, P3) | B0; TdecayBnoD; TdecayL30k100W20; TdecayL20k100W20 s3/s5/s7; Q3P3 (=TdecayB0W20c3) | 11-01, 11-15..11-25, 12-03 | B0 .563; noD .547 (3c, vs B .556 3c), 40: .513 (3c); main .526; DEC20 .535/.526/.531, 40: .524/.520; ×3 .518 (hdev .699, vs W20 .531) | No schedule beats B0. ×3 passed hdev screen but failed 5-set (H3 closed). | noD is on the −0.5 lineage (−1.2 [−2.5,+0.2] vs B, n.s.). Main/DEC20/×3 are at 20k (and main/DEC20 at K=100): cap confound |
| Teacher top-K | 32 (B0) vs 100 | TdecayB0k100W20 (20k); main runs L30k/L20k used K=100; S1k100 (7k) | 11-13; queued 12-04 | k100W20 .544 vs W20 .531 (same 20k setting); S1k100 pending (p96) | +1.3 at 20k, within noise | 1 seed. K=8 and K=64 were queued 11-06 (a173) and never run (queue/held_archive/held_1108_fwdkl) |
| KL direction | forward top-K (B0) vs reverse (rv) | TdecayB0rv | 11-08 | .553 / 40: .510 / 60: .487 (B0 .563/.529/.506) | Same peak, same decline. Keep forward. | 1 seed |
| Teacher after step 20: identity | frozen base (off); frozen B0r-20 self (P1, T′); base continued (P1c); step-20 self with weight restart at 1 (TteachR2) | Q3P1_tnew20k; TteachCR2L30k100W20 (T′); Q3P1c_told20k; TteachR2L30k100W20 | 11-22..11-24, 12-03 | T′ g30 .561 then g40 hdev .471 (33k tokens, runaway); P1 AIME24 .604, 28k tokens; P1c hdev .645, AIME24 .673; TteachR2 g30 hdev .655 | Any teacher after step 20 hurts (new teacher: length runaway; old teacher: too short). H1 closed. | 1 seed each; main (20k) lineage for T′/TteachR2 |
| Teacher weight decay to 0 by step 20, then continue | DEC20 (cap 20k); c7 (DEC20 at cap 7k) | TdecayL20k100W20 s3/s5; TdecayL20k100W20c7 | 11-23..11-25 | DEC20 s3 .519/.535/.524 at 10/20/40, s5 .526/.520 at 20/40; c7 at 10 .515, at 20 hdev .684 only (5-set not found) | Flat, no rise; peak lower than B0. Closed. | 20k cap + K=100 |
| Rows the teacher KL covers | all rows (default); only reward-1 rows (S1tcorr); not on truncated rows (S1nocut); not on truncated rows + mask outcome + uniform (UC) | S1tcorr; S1nocut; TdecayB0UC | 12-05; 11-10 | S1tcorr a3 .616 (base .659); S1nocut a3 .618; UC .481 | All three worse. "Drop cut rows" is not a fix. | 1 seed; UC mixes 3 changes |
| Teacher form: RLSD-style advantage reweighting instead of KL | PFX_RLSD (teacher log-ratio reweights advantage) | TrlsdL30W20 | 11-19 | 10-100: .452/.479/.494/.519/.512/.524 | Slow, rising (only teacher variant that rises to step 100), never reaches .55 | 20k main lineage, 1 seed |
| EMA / periodically refreshed teacher during stage 1 | - | - | - | - | NOT tried for RLBT (SDPO-EMA baseline only) | - |

### A2. Reward and penalty

| axis | values tried | run names | date | 5-set at 20 / later | verdict | confidence, confounds |
|---|---|---|---|---|---|---|
| Truncation reward | −0.5 (B) vs 0 (B0) | TdecayB vs TdecayB0 | 11-02 | B .548 / 40 .510 / 100 .483; B0 .563 / .529 / .486 | 0 is better by −1.5 [−2.8,−0.3] (pooled 20+40). B0 = recipe. | 1 seed |
| Truncation masked (DAPO overlong filtering) | mask outcome loss only, teacher KL stays (B0mask, S1xmask); mask from step 60 (Bmask60); mask + no teacher on cut + uniform (UC); mask on the no-teacher control (hedgeCM) | TdecayB0mask; TdecayBmask60; TdecayB0UC; hedgeCM; rl_S1xmask (held as duplicate 12-05) | 11-01..11-10 | B0mask .546 / 40 .502; Bmask60 80: .502 (3c, vs B80 .497); UC .481; hedgeCM .456 (3c, = hedgeC) | Masking does not stop the decline; full mask (UC) is worse (lengths run on, test cuts .17). Closed. | 1 seed; mask keeps teacher KL on cut rows (11-09 caveat) |
| ×2 weight on truncated right-first rows (BREAK_W bug before 11-10, inside B0) | bug on (old B0, S1rcut) vs fixed (B0r) | TdecayB0 vs TdecayB0r; S1rcut s3/s5 | 11-10, 12-05 | S1rcut s3 a3 .679 (B0r .659), s5 a3 .665 (B0r s5 .667), s5 5-set .543 (B0r s5 .555) | s3 +2, s5 tie/−1.2: no clear effect. bw1 (BREAK_W 1) never run. | 2 seeds, opposite signs |
| Asymmetric cap: right-first rows > 7,168 count as cut (×2), wrong-first keep 20k | S1asymx2 | rl_S1asymx2_s3_L20 | 12-05 | a3 .639 (base .659), 14.0k tokens | FAIL | 1 seed |
| Repetition penalty | REP .25 (default, after 3 equal boxes) | - | - | - | NOT varied (rp0 queued 11-06, never run) | - |
| Entropy bonus (no teacher) | coef .001/.003/.01/.03/.1 | Ctrl0ent1/3/10/30/100 | 11-08 | .462/.447/.454/.448/.446 (Ctrl0 .446) | Widening alone gives no gain. Closed. Never tried WITH the teacher. | 1 seed |
| PPO clip | clip-high .28 (default) vs symmetric .2/.2 | rl_S1xsymclip_s3_L20 | queued 12-05 | pending (p103) | open | - |
| Advantage std normalisation | on (default) vs off (Dr. GRPO) | rl_S1xnostd_s3_L20 | queued 12-05 | pending (p89) | open | - |
| Loss aggregation | token-mean (default) vs sum / 7,168 per row (Dr. GRPO) | rl_S1xfixnorm_s3_L20 | queued 12-05 | pending (p89) | open | - |
| Reference KL (KL_COEF) | 0 always | - | - | - | NOT varied | - |

### A3. Length

| axis | values tried | run names | date | 5-set at 20 / later | verdict | confidence, confounds |
|---|---|---|---|---|---|---|
| Continuation cap, stage 1 | 7,168 / 12,288 / 16,384 / 20,480; 5,120 queued | B0, B0r; TdecayB0L12; TdecayB0U16; TdecayB0W20; S1cap5 | 11-04..11-13; 12-04 | 7k: B0 .563, B0r .548/.555/.547, mask .546, rv .553; 12k .533 (40: .509 3c); 16k .511 (40: .505) ; 20k W20 .531 (40 .503, 100 .471), k100W20 .544, P20 .526; 5k pending (p96) | 7k peak ~.55, caps ≥12k ~.53. Decline after 20 at every cap (12k, 16k, 20k too). | U16 also uniform sampling; 1 seed per cap except 7k |
| Train length at test time | 16k hard test cap; equal-budget regrade | a197 | 11-09 | RLBT 20 at 16k .386 vs 40 .476 | Step-20 peak = long-thinking mode (>20k tokens). | analysis |
| Staged cap inside stage 1 (e.g. 7k then 20k) | - | - | - | - | NOT tried | - |
| Staged cap across stages | 7k stage 1 → 20k continuation, teacher off (Q2B); 7k → full-solution GRPO 20k (C) | Q2B_toff20k; Q2C_grpo20k | 12-02..12-04 | Q2B g30/g40/g60 .541/.532/.516; C .562/.563/.550 | C holds within −1.5 to g60 (one seed); Q2B declines | 1 seed (C s5 running) |

### A4. Data

| axis | values tried | run names | date | 5-set at 20 / later | verdict | confidence, confounds |
|---|---|---|---|---|---|---|
| Sampler | class-balanced weights (default; 64 mixed rows get 51% of draws) vs row-uniform vs problem-uniform | B vs TdecayBU (7k, −0.5); TdecayB0U16 (16k); TdecayB0P20 (20k, pweight) vs W20; U on 20k main (TdecayPL30k100W20); S1unif (7k, queued) | 11-02, 11-10..11-22, 12-04 | BU .533 (3c) vs B .556 (3c), −2.4 [−4.2,−0.6]; 40: .519 (3c); U16 .511; P20 .526 vs W20 .531; PL30k .501/.509/.519 at 10/20/40 vs main .522/.526/.502 | Uniform lowers the peak (−1.7 to −2.4) and flattens the curve; does not raise. Tried 4 times. S1unif is a 5th repeat. | each 1 seed, different caps |
| Wrong-first rows only | right-first weight 0 | rl_S1wrong_s3_L20 | 12-05 | .552 (B0r s3 .548), a3 .667 (PASS screen), hdev .671 | tie (+0.4) | 1 seed |
| First-attempt source | stored base attempts (default); fresh attempts by B0r-20, teacher off, cap 12k (P2); online attempts each step (Tonl, 20k main); new prefixes + teacher refresh (R2) | Q3P2_fresh12k; TonlL30k100W20; R2 | 11-19..11-22, 12-03 | P2 hdev .671/.677 at g30/g40 (screen FAIL, 5-set not found); Tonl .498/.508/.495/.488 at 10/20/40/60; R2 OOM at step 9 | Fresh attempts do not help. P2 has only 15% wrong-first rows (orig 40%). | P2 confounds cap 12k + data; Tonl on 20k main |
| Pool size / breadth | 1,190 rows / 893 problems (always) vs 2,809 problems, one attempt each, uniform (D28, 7k; D28L16, 16k) | TdecayB0D28, TdecayB0D28L16, Ctrl0D28 | 11-09..11-10 | no eval: D28 stopped at step 43, D28L16 at 38 (20k unification, 11-10); evals cancelled; checkpoints gone | NOT measured. Training logs: D28 informative 10.1/32 at steps 1-10 vs U16 3.5, P20 3.8 (uniform on 1,190) | tried, no result |
| Difficulty filter for the current model (refresh which problems are mixed) | - | - | - | - | NOT tried (no dynamic sampling, no re-screen) | - |
| Mixing full-solution (no prefix) rollouts into stage 1 | prefix kept on round(λ·32) prompts, rest plain GRPO (PFX_MIX, "B") | TmixL30k100W20 | 11-22..11-25 | .516 / .537 at 10/20 (main .522/.526); stopped at step 45 | +1.1 over its control at 20, inside noise; not run to end | on the 20k K100 DEC30 main, 1 seed |

### A5. Schedule, batch, model

| axis | values tried | run names | date | 5-set at 20 / later | verdict | confidence, confounds |
|---|---|---|---|---|---|---|
| Steps | 10 / 20 / 40 / 60 / 80 / 100 | B0, B, W20, main | 11-01..11-25 | B0 10: .525 (3c), 20 .563, 40 .529, 60 .506, 80 .490, 100 .486 | 20 is the peak for every RLBT run | many runs agree |
| Learning rate | 1e-6 only | - | - | - | NOT varied (lr5 = 5e-6 queued 11-06, never run) | - |
| Group size / batch | 32 problems × 8 continuations only | - | - | - | NOT varied (g4 queued 11-06, never run; 4× accumulation suggested by Fable 11-10, never run) | - |
| Stage 2 after step 20 | teacher off 7k (A=Q2A); teacher off 20k (B=Q2B); full-solution GRPO 20k (C=Q2C); teacher off on 20k main (TO); full-solution GRPO on 20k main (A20); fresh attempts (P2); new / old teacher (P1/P1c); slow decay (DEC20) | Q2A, Q2B, Q2C, ToffR2/Toff3R2, pub_r20kwA20_grpo, Q3P2, Q3P1, Q3P1c | 11-22..12-04 | Q2A g30/40/60 .549/.537/.492; Q2B .541/.532/.516; C .562/.563/.550; TO g30/40/60/80 .524/.546/.517/.536; A20 .534/.535/.527 | Only full-solution GRPO holds (C: −1.2 at g60, inside −1.5). Nothing rises. | 1 seed (C s5 running). All stage-2 runs restart the optimizer (weights-only checkpoint) |
| Start step of stage 2 | 20 only | - | - | - | NOT tried at 10 or 15 (B0 step 10 is .525 3c; main step 10 .522) | - |
| KL to the blind teacher on full-solution tokens (stage 2, or stage-1 mix) | - | - | - | - | NOT tried | - |
| Checkpoint merge / weight averaging (e.g. step 20 + C step 20, or 10+20) | - | - | - | - | NOT tried (only FSDP→HF merges for eval) | - |
| Seeds of the recipe | B0r s3/s5/s7 | TdecayB0r_s{3,5,7} | 12-04 | .548 / .555 / .547 | stage 1 reproduces at ~.55 | 3 seeds |
| Model size | 1.7B non-thinking RLBT | pm893_q17t44_B | 11-05 | hdev .180/.191/.204/.234 (base .215) | fails (no text after the first box in non-thinking mode); thinking-mode 1.7B/8B never trained | - |

## B. Not tried at all
1. Earlier stage-2 start (switch to full-solution GRPO at step 10 or 15 instead of 20).
2. Checkpoint averaging (stage-1 step 20 with C step 20/40, or steps 10+20) — no training cost.
3. KL to the frozen blind teacher on full-solution rollouts (stage 2 GRPO + small blind-teacher KL; or full-solution rows with teacher KL in stage 1).
4. Staged cap inside stage 1 (7k for steps 1-15, then 20k), or a cap schedule in stage 2.
5. Refreshing the informative-problem set for the current model (re-screen the 5,757-row pool with the step-20 model, or dynamic sampling that drops all-same groups).
6. A larger informative pool with an eval (D28 was stopped before any eval).
7. Learning rate other than 1e-6; group size other than 8; batch other than 32 (all three queued once on 11-06, never run).
8. Repetition penalty off (rp0), BREAK_W 1 (bw1), reference KL > 0.
9. Entropy bonus together with the teacher.
10. Symmetric clip, no std norm, sum-norm loss: queued 12-05, not yet run.

## C. Tried only with a confound (do not cite as a clean answer)
- Constant teacher weight (noD): on the −0.5 truncation lineage; vs B −1.2 [−2.5,+0.2].
- Teacher ×3 (P3): at cap 20k only; its control (W20, .531) is already 3 pts below the 7k recipe.
- K=100: at cap 20k only (S1k100 at 7k is queued).
- Linear decay 20/30: at cap 20k with K=100.
- Uniform sampling: each test also changed cap or truncation (BU on −0.5; U16 at 16k; P20/PL30k at 20k; UC with mask + NOCUT).
- Truncation mask: mask keeps teacher KL on cut rows; the clean form (UC) also changed the sampler.
- Fresh first attempts (P2): cap 12k and only 15% wrong-first rows.
- Row mix of full-solution rollouts (Tmix): on the 20k main (K=100, DEC30), stopped at 45.
- Online first attempts (Tonl), RLSD-form teacher (Trlsd), teacher refresh (T′, TteachR2): all on the 20k main.
- Broad pool (D28): no eval at all.
- Every stage-2 arm: fresh optimizer state (weights-only checkpoints), and stage-2 arms on 7k vs 20k differ in cap too.

## D. What the models write (Part B, first reading of outputs, 12-05)

Same 60 problems (AIME25 30 + HMMT25 30) × 16 samples = 960 solutions per model; same sampler seed, so all models start with the same words.
Accuracies reproduce the summaries (one HMMT25 cell .3604 vs .3625, last-box grader vs full-text grader).
Script and per-row data: `/hdd_data/seungpil/scratch/analysis/audit_1205/partb.py`, `partb_summary.json`, `partb_rows.json`, `show.py`.

| measure | base | stage 1 step 20 (B0r) | continued, g60 (Q2A step 40) | stage 2, g40 (C step 20) |
|---|---|---|---|---|
| final acc | .382 | .490 | .433 | .487 |
| first-box acc | .361 | .474 | .428 | .473 |
| tokens / solution (mean; median) | 9.1k; 7.1k | 22.6k; 23.4k | 13.2k; 12.0k | 22.5k; 22.9k |
| tokens before first box (mean; median) | 6.1k; 6.6k | 20.4k; 19.5k | 12.4k; 11.2k | 20.2k; 19.9k |
| tokens after first box (mean; median) | 3.0k; 111 | 2.2k; 887 | 0.75k; 1 | 2.3k; 854 |
| boxes per solution (median; p90) | 2; 23 | 3; 7 | 1; 3 | 3; 7 |
| check words before first box ("wait", "verify", "let me check"; mean, per 1k tokens) | 7.7, 1.24 | 46.4, 2.25 | 18.6, 1.37 | 44.0, 2.18 |
| small-case test before first box | .07 | .14 | .08 | .15 |
| solutions that change the answer | .129 | .072 | .062 | .079 |
| changes: wrong→right / right→wrong / wrong→wrong | 21 / 1 / 102 | 16 / 1 / 52 | 5 / 0 / 55 | 16 / 2 / 58 |
| cut at 38,912 | .089 | .134 | .022 | .129 |
| no box | .003 | .071 | .011 | .064 |
| repeated-line share (lines ≥20 chars seen twice) | .095 | .135 | .094 | .135 |
| last 3 boxes equal | .368 | .495 | .127 | .486 |

Reading.
- Almost all of the gain is in the first box (+11.3 first-box vs +10.8 final). Changing the answer after the first box adds only 0.5-2.1 pts (base 2.1, step 20 1.6, g60 0.5, C 1.4).
- Step 20 does its work before it commits: about 3× the tokens before the first box, about 6× the check words (also about 2× per 1k tokens), and twice the small-case tests. It reaches the same wrong value as the base (for example 4208 on AIME25 #25) but does not box it at once. It doubts the count and tests a small case, and in 15 of 16 samples it ends at 113 (g60: 1 of 16, base: 4 of 16).
- g60 (continued continuation training) loses this work and nothing else. The first box comes at 11k instead of 19.5k tokens, check words fall to 18.6, and the text after the first box is nearly empty (median 1 token). It commits after one quick "is this right? yes". Cuts drop to .022, so the loss is not from truncation.
- Stage 2 (C) keeps the step-20 behaviour almost unchanged: the same lengths, checks, and changes. It holds the peak. It does not add a new skill.

Snippets (AIME25 #25, gold 113; the base and both models first reach 4208):
- Step 20, sample 3: "So the answer is 4208? / But let me verify with a known example or smaller case. / … Take d=1." (13 later mentions of 4208, final box 113)
- g60, sample 3: "So total = 4208 / But wait: is this the number of **pairings**? Yes. / … So final answer: \boxed{4208}"

## E. Problem selection (Part C)

Script `/hdd_data/seungpil/scratch/analysis/audit_1205/partc.py`, output `partc_out.txt`.
- Training file `mc_pfx_hedge_route.parquet`: 1,190 rows / 893 problems, 470 wrong-first rows. Base continuation success p_succ: 97.8% of right-first rows have p=1, and 89.1% of wrong-first rows have p=0. Only 64 rows (63 problems) are mixed (0<p<1): 48 wrong-first and 16 right-first.
- The class-balanced sampler puts 51.3% of the expected draws on those 64 rows. The effective number of rows is 224 (1/Σw²), and 52.9% of the weight is on wrong-first rows.
- B0r rollouts (`[MC][PFX]`, 32 groups per step): informative (mixed) groups are 14,10,4,7,13,12,9,12,10,17 at steps 1-10 (mean 10.8) and 19,14,13,16,10,14,11,15,13,10 at steps 11-20 (mean 13.5). After step 10 a share of the "informative" groups is mixed only by truncation (cut rows 40 → 204 of 256 by step 20).
- In steps 1-20 the `[MC][IDS]` list shows about 29 distinct problem ids per 32 draws and 264 distinct ids in total. The most-drawn id appears in 11 of 20 steps. Note: `problem_idx` is not unique (528 ids for 893 problems), so these counts are approximate.
- Uniform draws on the same 1,190 rows: informative groups at steps 1-10 are 3.2 (U, 7k), 3.5 (U16), and 3.8 (P20), against 10.8 (B0, weighted) and 9.3 (W20). This is why uniform sampling lowered the peak each time (BU −2.4 [−4.2,−0.6] at 20, U16 .511, P20 .526 vs W20 .531, U on the 20k main .509 vs .526). Its curve was flatter, but it never went higher.
- Wider pool: the ledger (11-09) gives 5,757 rows / 1,962 problems in the cut pool, with about 223-228 mixed rows, so about 160 informative rows exist that the 1,190-row file leaves out. In the cleaned DAPO (12,313 problems), 22.9% of the 4B problems are 1-3/4 correct, about 2,800 candidates (10-31 ledger). The D28 broad set (2,809 problems whose 4 base answers disagree, uniform, one attempt each) gave 10.1 informative groups at steps 1-10 without repetition, the same as the weighted sampler. It was stopped at step 43 (D28L16 at 38) during the 20k unification on 11-10. No eval was run and the checkpoints are gone.
- "More informative problems" was tried only as D28 (no result), as P2 (fresh attempts: 554 rows, only 15% wrong-first, so fewer mixed rows, screen FAIL), and as online attempts (20k main, .508). Re-screening which problems are mixed for the current model (step-20 model, or per-step dynamic sampling) was never done.
