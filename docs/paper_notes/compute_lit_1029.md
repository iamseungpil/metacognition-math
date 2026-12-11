# Compute accounting (10-29): our runs and offline-distillation literature

Script: `/hdd_data/seungpil/scratch/analysis/u_checks_0925/a131_flops.py` -> `paper/figures/data_flops.json` -> `fig_flops43` (figs_behavior.py).
Existing table `paper/sections/en/app_compute.tex` (compute_table.py) counts the 60-step protocol with the attention term; this note counts the 20-step comparison without it.

## Our accounting assumptions
- N = 4.0e9 (Qwen3-4B-Instruct-2507, policy and teacher). Forward 2N/token, training 6N/token, generation 2N/token, prompt prefill 2N/token. Attention quadratic term and gradient checkpointing ignored. Evaluation not counted.
- Step = 32 prompts x 8 rollouts = 256 rows. From logs (measured): response_length/mean R, prompt_length/mean P (P includes the ~5.7k-token fixed prefix), [MC][TCTX] blind/doubt row counts and scored tokens.
  rollout = 2N(256R + 32P) (prefix caching, est.); training = 8N * 256(P+R) (6N update + 2N old-log-prob forward); teacher = 2N * sum(context + response).
- Reference-model pass (runs in the logs, KL_COEF=0) is not counted for any method.
- Teacher context (ours, route mode): blind rows 200 + R (200 is the compute_table.py constant, est.), doubt rows P + 20 + R. Response tokens scored are exact.
- Data generation (shared, measured tokens): selection pool 151M tokens (9,600 problems x 4, base model) = 1.21e18; screening 12.70M generated tokens = 1.02e17; box-scoring forward 40.69M tokens = 3.26e17. Prefix methods pay all three, full-solution GRPO pays the pool only. The whole pipeline is charged to a 20-step run that reads 640 of ~3,600 prefix rows (conservative against us).
- Matched SDPO/RLRT/RLSD/OPSD runs do not exist: rollout and training lengths are borrowed from same-data GRPO (hedgeC), teacher forward is est. (SDPO/RLRT: 50% rows, P + R + R; RLSD: P + 30 + R; OPSD: P + 500 + R).
- Pair-SFT: SFT tokens 54.35M (mean of seeds 3, 5; 120 steps; checkpoints/a84_sft_pair_s*/it1/train_log.jsonl) x 6N; data = shared pool + screening.

## Results (1e18 FLOPs)
| method | rollout | teacher | training | data gen | total | acc (AIME24/25+HMMT25 avg@16) |
|---|---|---|---|---|---|---|
| GRPO full solutions (60 steps, grpo_s3) | 0.68 | 0 | 2.80 | 1.21 | 4.69 | .481 |
| GRPO same data (hedgeC, 20 steps) | 0.07 | 0 | 1.08 | 1.64 | 2.78 | .453 |
| Pair-SFT | 0 | 0 | 1.30 | 1.64 | 2.94 | .525 |
| Ours (20 steps, 2 seeds) | 0.14 | 0.23 | 1.38 | 1.64 | 3.39 | .532 |
| SDPO / RLRT / RLSD / OPSD (matched, est.) | 0.07 | 0.15 / 0.15 / 0.27 / 0.29 | 1.08 | 1.64 | 2.93 / 2.93 / 3.05 / 3.07 | not run |
Run only (without data generation): ours 1.75 vs same-data GRPO 1.15 (+52%); with data generation +22%. Reason: our responses are longer (2.7k vs 0.9k tokens/row) plus the teacher forward. One-H100 step time (sum of timing_s/step): ours ~10.1 h, hedgeC ~6.7 h, full GRPO (60 steps) 35.2 h.

## Literature (offline distillation / data generation)
Rule: generation = 2 * N_teacher_active * tokens, SFT = 6 * N_student * tokens * epochs, tokens = traces * avg length. Unreported length -> 3.6K (lowest cited: s1 Table 7), unreported epochs -> 1; such totals are lower bounds (L). "n/r" = not reported.
| method | teacher (active) | traces SFT / generated | avg len | student, epochs | gen FLOPs | SFT FLOPs | total | AIME24 | citation |
|---|---|---|---|---|---|---|---|---|---|
| s1-32B | Gemini 2.0 Flash Thinking (size n/r) | 1,000 / 59,029 (pool) | 3.6K pool avg; s1K n/r | Qwen2.5-32B-Instruct, 5 ep | n/r | 3.5e18 (L) | >=3.5e18 | 50.0 (56.7 w/ budget forcing) | 2501.19393: Sec. 2, 2.1, Table 7 (avg 3.6K), App. D (5 ep), Table 1 |
| LIMO | R1, R1-Distill-32B, QwQ-32B; samples n/r | ~800 / n/r (pool 2,125 questions) | n/r | Qwen2.5-32B-Instruct, 15 ep | n/r | 8.3e18 (L) | >=8.3e18 | 63.3 | 2502.03387: Sec. 1, 3.1.2, 4.1, Table 1 |
| OpenThinker3-7B | QwQ-32B (32B) | 1.2M / 1.2M kept (discards n/r) | 11.5K (12K-instance default set) | Qwen2.5-7B-Instruct, 5 ep | 8.8e20 (L) | 2.9e21 | 3.8e21 | 69.0 | 2506.04178: Sec. 4-5, App. Table 9 (5 ep, >31.6K), Table 22 (11.5K), Table 1 |
| Light-R1-32B | DeepSeek-R1 (37B of 671B) | >70k / ~76k queried | n/r | Qwen2.5-32B-Instruct, epochs n/r | 2.0e19 (L) | 4.8e19 (L) | >=6.9e19 | 76.6 | 2503.10460: Sec. 1, 3.1 (stage 1 only; 3k stage 2, DPO, R1 filtering not counted), Table 2; 37B: 2501.12948 |
| R1-Distill-Qwen-32B | DeepSeek-R1 / V3 (37B of 671B) | 800k / 800k (600k reasoning + 200k other) | n/r | Qwen2.5-32B, 2-3 ep | 2.1e20 (L) | 1.1e21 (L, 2 ep) | >=1.3e21 | 72.6 | 2501.12948: App. B.3.3, B.4.3, Table 15; activated params table |
| Sky-T1-32B-Preview | QwQ-32B-Preview (32B) | 17K / 17K | n/r | Qwen2.5-32B-Instruct, 3 ep | 3.9e18 (L) | 3.5e19 (L) | >=3.9e19 | 43.3 | NovaSky blog novasky-ai.github.io/posts/sky-t1 (also 19 h on 8 H100, <$450); s1 Table 1 |
| Bespoke-Stratos-32B | DeepSeek-R1 (37B) | 17K / 17K | n/r | 32B (base n/r), epochs n/r | 4.5e18 (L) | 1.2e19 (L) | >=1.6e19 | 63.3 | Bespoke Labs blog bespoke-stratos (data in 1.5 h); s1 Table 1 |
With 11.5K-token traces (OpenThoughts Table 22) the lower bounds rise about 3.2x (JSON field `total_if_L11p5K`). Parameter counts are the nominal sizes in the papers (32B, 7B, 37B active).

## Caveats
- Literature students are 7-32B and AIME24 is a single benchmark; our points use AIME24/25 + HMMT25 mean on a 4B model. The figure is about cost scale, not a ranking.
- Not found in the sources: avg trace length of s1K, LIMO, Light-R1, R1 distillation, Sky-T1, Bespoke; epochs for Light-R1 and Bespoke; Gemini size; number of candidate solutions in LIMO. Light-R1's PDF text (v4) was read by pdftotext; epochs may sit in a table I did not find.
- ACC for Pair-SFT = mean of s3 .525 and s5 .524 (data_behavior.json); ours = mean of .540/.524; GRPO full .481 from the main table (62.7/51.0/30.6).
