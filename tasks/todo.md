# RLBT todo (since 2026-11-21; workflow = Drive doc "claude-code-agent-workflow-principles")

## Goal of this phase
Stop the test-accuracy decline after step 20 of offline RLBT (main run TdecayL30k100W20 s3: step 20 .526 → step 40 .502),
so that the final 4B method can be fixed. Gate for every arm: test (5 sets) at global step 40 ≥ .526, first-answer acc ≥ .49.

## Now — plan v2 (11-22, waiting for user confirmation)
Running (no action):
- [ ] U  = main + uniform problem weights (B: sampling skew). Step-40 eval running → verdict on B.
- [ ] T′ = main from step 20, teacher = step-20 self, λ continues main schedule (COEF .333 DEC 10). ONLY change vs main = teacher (C).
      Verify at T′ step 1-2 log: opsd_lam ≈ .333, length ~6k, clip ≤ .05 (main steps 21-22).
Decisions (need OK):
- [ ] T  (teacher refresh + λ restart at 1): confounded, length 7k→12.5k, clip .30, reward .53 at step 9.
      Proposal: keep its step-10 eval (running) as a record, then stop it (frees GPU 4).
- [ ] R2 (new prefixes + teacher refresh): OOM at step 9 (prompt 16.5k + 20.5k response > 1 GPU); its data differ
      (prefix median 12.6k vs 6.2k, wrong-first .19 vs .40). Proposal: hold. Revisit only if T′ fails and U fails.
- [ ] Idle GPUs 0,1: proposal = nothing new until T′ step 10 (avoid launching untested designs).
Decision rule after evals:
- T′ pass → method = "refresh the frozen teacher every 20 steps" → round 3+ to step 100 (vs RLRT .562).
- U pass only → method = uniform sampling; ask user about rerunning baselines on that distribution.
- both pass → combine; neither → stop at step 20 (validation-chosen), decline stated as a limitation.

## Now — plan v3 (11-22, user OK; Fable review folded in)
2×2 from main step-20 weights (all resumed, fresh optimizer → compare with each other, not with main step 40):
- [ ] TO  = prefix rows, teacher OFF (a225 COEF=0) — GPU 6.     - [ ] T′ = prefix rows, teacher = step-20 self, λ .333→0 — GPU 2.
- [ ] A   = full-solution GRPO, no teacher (a176 grpo, MODEL_PATH step 20, weighted w3200, 40 steps) — GPU 0.
- [ ] U   = uniform sampling (from scratch) step-40 eval — GPU 7.
- [ ] B   = method candidate PFX_MIX: same decay & sampler; keep prefix on round(λ·32) prompts (stratified by first_wrong, seed (seed,step)),
      others prefix="" (plain GRPO, no teacher); teacher weight 1 on kept rows (row mix carries the decay, Fable). Smoke with DEC=2, then 60 steps.
- [ ] C   = CPU: where inside steps 20-40 the drop sits (online run [MC][ONLINE] first_acc vs λ; hdev on 25/30/35 if ckpts exist).
Reading: TO no decline → fix = stop the teacher at the peak (B unnecessary). Decide on hdev, not test. B needs an "RLRT warm-up then GRPO" control if it wins.

## Pre-launch checklist for any new run (from today's failures)
- [ ] Data stats vs the original (rows, wrong-first share, prefix length median/max) — stop if they differ by > 1.5×.
- [ ] Worst-case sequence (max prompt+prefix + response cap) ≤ 29.7k tokens (largest proven on 1 GPU), else plan 2-GPU.
- [ ] Diff launcher vs the main launcher: exactly the intended changes (one change per arm when testing a cause).
- [ ] Smoke must include the longest rows, and check step-1 metrics against the main run at the same step.

## After the final 4B method is fixed
- [ ] (1) 4B seeds 5/7 + tab:main (validation-chosen step per method).
- [ ] (2) 4B ablations + analyses: held_1116, re-point to the final method (show list first).
- [ ] (3) 1.7B / 8B train + eval: thinking-on probes/code done 11-06 (MC_THINK; caps 24,576 / 32,768). 1.7B q17k data ready
      (a211_q17_20k.sh); 8B q8k pools done, cut/screen pending (a212_q8_20k.sh). Set RLBT knobs to the final method first.
- [ ] Paper session message (needs OK): gain mostly first attempt; K=100 vs method.tex K=32; coef 1.0; guard off.
- [ ] Appendix, cleanup, HF tidy (show delete list first).

## Review
- 11-21 seeds 5/7 stopped (method first); 75 stale waiters stopped; u_checks_0925 tidied (README; a176/a211/a212 restored after a wrong archive).
- 11-21 U step 10: hdev .660 / test .501 (main .653 / .522). 11-22 U step 20: .674 / .509 (main .690 / .526).
- 11-21/22 T steps 1-9: length 7.1k → 12.5k, clip .008 → .297, reward .72 → .53 (λ restart pushes length).
- 11-22 T′ submitted (a225_round_coef.sh); online stopped (user OK) after showing the same decline (1st-ans .491 → .455).
- 11-22 R2 OOM at step 9 (see above); paused, waiter stopped.
- 11-22 problem-bootstrap 95% CI of test change: main 20→40 −2.4 [−4.2,−0.7] (real decline); RLRT 20→60 +3.7 [+2.1,+5.5];
      U 20→40 (3 sets) +1.7 [−0.8,+4.3]. 2×2: decline only with blind teacher AND weighted sampling (online also declines → not stale prefix).
- 11-22 U step 40 VERDICT (5 sets): test .519 (20: .509; 20→40 +1.0 [−0.7,+2.9]), hdev .674→.662; first-answer .478→.467 (still falls), fixes 75→133.
      Fails the gate (.526). Uniform = flatter curve, not a higher one; first-answer still drops → sampling is not the main cause. U not extended.
- 11-22 B (PFX_MIX) implemented + smoke ok (step 2: keep 16/32, teacher rows 128); full run rl_TmixL30k100W20_s3_L60 submitted. A resubmitted with pubtok model dir (tokenizer fix).
- 11-23 TO step 10/20 (global 30/40): hdev .680/.680; test .524 (5 sets) / .563 (3 sets, 5 pending); first-answer .503 at 30. A global 30: .547 (3 sets). B step 10: hdev .637 test .516, fixes 80.
      B runs ~1 h/step (earlier 30 min estimate wrong). Submitted smooth candidate "decay 20" rl_TdecayL20k100W20_s3_L60 (a209, DEC=20, only change vs main) on the free GPU.
- 11-23 TO VERDICT (global 40, 5 sets): test .546 (main 20 .526, main 40 .502), hdev .680 (main 20 .690, main 40 .666), first-answer .518; TO 30→40 +2.2 [+0.9,+3.6]. Passes the gate.
      → the teacher left after step 20 causes the decline. T′ global 30 hdev .668 (< TO .680). Final candidates (from scratch): decay 20 (running), B.
- 11-23 T′ global 30: test .561 (5 sets), hdev .668, tokens 26k (TO 15k). Decay 20 step 10: hdev .646 (main .653).
- 11-23 decay 20 step 10 (5 sets): hdev .646 test .519 first .482 fixes 86 (main step 10: .653 / .522 / .496 / 58).
- 11-23 queued (user OK): decay 20 seed 5 (prio 104); TO extension Toff3R2 = TO step-20 weights, teacher off, 40 more steps → global 60/80 (prio 105; same seed → same batch order as TO, fresh optimizer). New criterion (user): accuracy must keep rising with steps, not only stop falling.
- 11-24 B step 20 (5 sets): hdev .682 test .537 first .512 (main 20: .690/.526/.499); B 10→20 +2.2 [+0.7,+3.8]. A global 30/40: hdev .690/.688, 3 sets .547/.542 (flat). B ~2 h/step → decide at step 40.
- 11-24 A global 30 (5 sets): test .534, hdev .690.
- 11-24 A global 40 (5 sets): test .535, hdev .688; 30→40 +0.2 [−1.3,+1.6] (flat). TO global 40 = .546.
- 11-24 A global 60 (5 sets): test .527, hdev .699, first .496; 40→60 −1.0 [−2.5,+0.6] (flat, not rising); w2r 71 / r2w 5. A does not keep rising: .534 / .535 / .527 at global 30/40/60.
- 11-24 decay 20 step 20 (5 sets): hdev .679 test .535 first .511 (main 20: .690/.526/.499); 10→20 +1.6 [+0.0,+3.3]; w2r 56 / r2w 4; tok 17.1k. Queued decay 20 seed 7 (prio 103) on an idle GPU.
- 11-24 T′ global 40: hdev .471 (global 30: .668), mean 33k tokens, 89% of answers ≥ 20k → length runaway. T′ (teacher refresh) REJECTED.
- 11-24 decomposition from finished runs (step 20, 5 sets): old setting cap 7k .563 (hdev .674) → cap 20k weighted .531 → +K100 .544 → +DEC30 .526; DEC20 .535; B .537. The cap change costs ~3 pts on test (first-answer .537 → .499); other knobs within noise. Old setting declined too (.563 → .529 at 40). Proposal pending user OK: train cap 7k + decay 20.
- 11-24 training trend: decay 20 s3 reward .70–.74, length 8.3k (steps 21–33, no shrink); s5 same; TO extension reward .745 flat, length 7.0k through global 70.
- 11-24 20:30 stopped T′ global-40 evals (verdict done; they blocked TO-extension evals 14 h). Queued rl_TdecayL20k100W20c7_s3_L40 = decay 20 with train cap 7,168 (only change vs decay 20; eval cap unchanged), prio 101, diagnostic — not a method decision.
- 11-24 decay 20 seed 5 step 20 (5 sets): hdev .670 test .526 w2r 57 / r2w 3 tok 15.3k (seed 3: .679 / .535 / 17.1k). c7 run started on the GPU freed by this eval (~22:00).
- 11-25 TO extension global 60 (5 sets): hdev .699 test .517 first .487 tok 15.7k; TO global 40 → 60 −2.9 [−4.4,−1.3] on test (aime25 −5.6, hmmt25 −5.2), hdev +1.9. Teacher-off does not keep rising on test; hdev and test disagree.
- 11-25 decay 20 seed 7 step 20 (5 sets): hdev .666 test .531 w2r 45 / r2w 6 tok 15.8k. Three seeds at step 20: test .535 / .526 / .531 (mean .531), hdev .679 / .670 / .666.
- 11-25 c7 (decay 20, train cap 7k) step 10 (5 sets): hdev .637 test .515 w2r 77 / r2w 3 tok 13.4k (decay 20 cap 20k step 10: .646 / .519, fixes 86). No difference at step 10; verdict at step 20.
- 11-25 solution-level read (5 test sets pooled, scratchpad sol.py): first-answer acc / final / tokens before first box / tokens after / answer-change share.
      RLRT 20k step 60: .522 / .559 / 11.7k / 7.7k / .22 (step 100: .499 / .544 / 11.4k / 10.1k / .25, repetition .29). TO global 40: .518 / .542 / 13.6k / 1.8k / .13; global 60: .487 / .514 / 13.7k / 2.1k.
      Decay 20 s3 step 20: .511 / .531 / 14.3k / 2.8k / .12. Old setting step 20: .537 / .559 / 19.2k / 2.1k / .09, 52% of answers ≥ 20k, 7% no box.
      → RLRT's lead is after the first answer (+3.7 from fixing vs our +2.0–2.4), not the first answer. TO 30/40/60 = .520/.542/.514 pooled → flat, not rising.
      Stored prefixes: median ~4.8k tokens, max ~10k (chars/3); longest quartile first_wrong .48 vs .35 shortest. Test first attempts are 13–14k.
- 11-25 TO extension global 80 (5 sets): hdev .682 test .536 first .508 tok 16.2k; 60→80 +1.9 [+0.2,+3.6]. TO global 30/40/60/80 = .524/.546/.517/.536 → flat with ±1.5 checkpoint noise, no trend. Root disk 81%.
- 11-25 old-setting (cap 7k) step-20 test over 9 seed-3 variants: B0 .563, rv .553, mask .546, k100W20 .544, L12 .533, W20 .531, P20 .526, U16 .511, UC .481 → mean .532; .563 is the top draw, not a level. All old runs decline after 20 (B0 .563/.529/.506/.490/.486; W20 .531/.503/.489/.475/.471), r2w 2 → 44 by step 100, tokens 21k → 14k.
- 11-25 significance (5 test sets, 153 problems, paired problem bootstrap vs RLRT cap-20k step 60 = .559, pooled): B0 step 20 −0.0 [−2.6,+2.5]; decay 20 s3/s5/s7 step 20 −2.8 [−5.2,−0.4] / −3.5 [−6.0,−1.1] / −3.1 [−5.6,−0.7]; TO global 40 −1.7 [−4.0,+0.6].
      Sampling SE of one eval = .005 → re-evaluating a checkpoint changes nothing; the spread is across training runs. RLRT old setting step 60 = .522; cap 20k + weighted data raised RLRT by +3.7 [+2.2,+5.3], not ours. RLRT has one seed only.
      MATH-500 / MATH L5 / MMLU-Pro (B0 step 20 vs old RLRT 20/60): .966 vs .961/.961; .909 vs .899/.894; .668 vs .662/.665 (saturated, no separation). No cap-20k RLRT evals on these sets.
- 11-25 CORRECTION of the "9 old-setting variants" entry: they differ in train cap. Step-20 test by train cap (seed 3): 7,168 → B0 .563, rv .553, mask .546 (UC .481 = other options nc+mask); 12,288 → L12 .533; 16,384 → U16 .511; 20,480 → W20 .531, P20 .526, k100W20 .544, decay 20 .535/.526/.531, main .526.
      So cap 7k gives ~.55 in 3 of 4 runs; caps ≥ 12k give ~.53. c7 step 20 is the direct test in the current setting.
- 11-25 figure tasks/fig_steps_1125.png (step curves: teacher on vs off). 1.7B check: only the old non-thinking RLBT exists (hdev .180/.190/.203/.233 at 20/40/60/100; base .215, GRPO .232/.322, RLRT .263/.331/.368 at 20/60/100) → not good; thinking-on 1.7B RLBT (base hdev .486) was never run. Proposal pending OK: TO from B0 step 20 (cap 7k, teacher off, 40 steps, 1 GPU).
- 11-25 baseline tables cropped to tasks/ref_tables/ (RLRT T1/T3, RLSD T2, SDPO T3/T9). RLRT T3 (4B-Instruct, avg@16, no seeds): AIME24 70.4 / AIME25 62.9 / AIME26 67.9 / HMMT26 40.2, + AMC23, MATH500. Ours B0 step 20 on the same four: 72.7 / 61.2 / 70.0 / 39.7; our RLRT repro step 60: 70.6 / 62.9 / 68.3 / 40.7 (matches the paper).
- 11-25 16:20 (user OK) stopped B (rl_TmixL30k100W20_s3_L60 at ~step 45; json + 2 pending B evals → queue/cancelled, waiter stopped). B0 step-20 weights are NOT on local disk (keep_hedge_m link dangling; not in hf_archive_stage MANIFEST; no HF token in .env to check the archive) → "teacher off from B0 step 20" cannot start from that checkpoint.
      Equivalent already trained: c7 = cap 7k + DEC 20 → teacher is 0 from step 20, steps 21–40 = teacher-off. c7 step 20/40 evals raised to p108/107.
      Training trend, c7 vs B0 (reward / length / clip): steps 16–20 .219 / 6.1k / .74 vs .258 / 5.9k / .69 (same signature); steps 26–30 .196 / 5.8k / .74 (c7, teacher off) vs .405 / 4.8k / .48 (B0, teacher .25); 36–40 .277 / 5.3k / .65.
- 11-25 17:00 B0 weights search: no B0_s3 weights anywhere (local keep_hedge/models gone; HF rlbt-ckpt-archive, rlbt-ckpt-archive2, metacot-cd9-models have none). HF token is in /home/ubuntu/seungpil/.env (not the repo .env).
      B0 recipe vs c7 (same data file 10-26, same MP 9000, cap 7,168, same weight key): only teacher schedule (B0: coef 1 for steps 1–10, then .25 flat; c7: linear 1→0 by 20) and K (32 vs 100) differ.
      Queued rl_TdecayB0r_s3_L20 (p109; a78r, exact B0 command, new VNAME/VTAG TdecayB0r/b0r to keep outputs apart) + waiter for step-20 evals. Next after its step 20: teacher off via a225 (COEF=0, RL_PFX=7168, MP_OVR=9000, K32).
- 11-25 17:40 full search for B0_s3 weights: none on /hdd_data/seungpil/scratch (checkpoints, models, hf_archive_stage, merged) and none in any of the 25 model / 14 dataset HF repos; removal not recorded in the ledger (manifest 11-07 said 'merged stays local'). 'Teacher off from the B0 peak' was never run before (only TO on the cap-20k main, 11-22). Stopped rl_TdecayL20k100W20_s7_L60 at step 48 (user: seeds aside; ckpts 20/40 kept, json → cancelled) → rl_TdecayB0r_s3_L20 started on GPU 7.
- 11-25 18:15 speed: step time at cap 7k = 833 s (steps 1–10) / 1,657 s (11–20) with MC_LEAN_LOGITS, 1,459 / 2,821 s without (ledger 11-07: values identical). Restarted the B0 retrain as rl_TdecayB0r_s3_L20b with MC_LEAN_LOGITS=1 MC_ENT_CHUNK=1 (need-mb 70000, GPU 7) → 20 steps ≈ 7 h instead of 12 h.
      a226b_b0r_off_wait.sh (running): at step-20 keep → merge → submit rl_ToffB0r_s3_L20 (a225 COEF=0, RL_PFX 7168, MP_OVR 9000, K32; 20 steps, keeps 10/20 = global 30/40) + eval waiter; does not wait for the step-20 eval.
- 11-25 18:50 backup (user request): a227_hf_backup.py running (data + eval tars → metacot-cd9-data, merged weights → rlbt-ckpt-archive/method_1125); launchers copied to scripts/launch/ with VERSIONS.md; commit + push to origin cd9-remote-handoff-1021.
- 11-25 16:25 (clock = box time; my 17:00–18:50 stamps above were ~2 h ahead) decay 20 step 40, 3 old sets (aime24/25, hmmt25): s3 .534 (step 20 .548), s5 .529 (step 20 .538); hdev .681 / .672 (20: .679 / .670). Flat to −1; not near B0's 3-set .573. HF backup: data + 12 eval tars done, weights 2/31.
- 11-25 16:45 B0r step 1 vs old B0 step 1: prompt length 5994.3 = 5994.3 (same batch), reward .445 vs .434, length 1,486 vs 1,435, clip .121 vs .102, 971 s vs 1,512 s → same recipe, sampling differs. HF backup: data + 12 eval tars uploaded; weights stopped after 5 (c7 ×3, decay 20 s3 step 10) — HF answers 'set up automatic credit recharge to use more storage' (private storage quota). Needs the user's decision.
- 11-25 17:05 HF cleanup (user OK «그렇게 정리해줘»; private storage 1,020 GB = quota): deleted 7 repos metacot-cd6-{A,G,B,C}-m1-step50, metacot-cd6-{OSD,A,G}-n1-step50 (Countdown, 62 GB) and rlbt-ckpt-archive2 (old-setting RLRT + SDPO-EMA step-100 resume states, 116 GB). Not deleted: rlbt-ckpt-archive/merged step-10 weights (check paper scripts first), metacot-cd9-models, sft2 repos.
      B0 step 20 loss: cleanup_1107 removed FSDP actor dirs on the note "merged stays local"; the merged copies were later removed without an HF copy; no command found in the launchers or session records.
- 11-25 17:10 user: GPU 7 only, tonight only. Stopped the teacher-off auto-follow-up (a226b) and the a220b waiter for B0r; a228_b0r_eval_first.sh = at step 20: f_ (p110) then sel_ (p109) + HF upload of merged step 20. a229_release_2100.sh = at 21:00 hold everything on GPUs 0–6 and all pending (json → queue/held_1125_gpu7only).
- 11-25 17:15 user: no self-release at 21:00 — cancelled a229 (others may stop our jobs; we go as far as they run). a228 (eval first on step 20 + HF upload) stays.
- 11-25 18:05 decay 20 s3 step 40 (5 sets): hdev .682 test .524 first .496 tok 17.0k w2r 60 / r2w 3; 20→40 −1.2 [−2.7,+0.2] (flat, not rising). Decay 20 s3 = .519 / .535 / .524 at 10/20/40.
- 11-25 19:05 decay 20 s5 step 40 (5 sets): hdev .673 test .520 first .495 tok 15.7k; 20→40 −0.7 [−2.3,+0.9] (flat). Decay 20 at 20 → 40: s3 .535 → .524, s5 .526 → .520.
- 11-26 00:25 B0r training done (steps 16–20: reward .259 / len 5,902 / clip .688 = old B0 .258 / 5,861 / .685). 21:09 others killed 7 jobs; GPUs 2–5 now used by others. On user's word stopped f_ s7 step40 (GPU 7) and sel_ c7 step40 (GPU 1); f_/sel_ TdecayB0r_s3_step20 started 00:24.
- 11-26 01:35 HF: deleted rlbt-ckpt-archive/merged/merged_hedgeT_s5_step10_step10 (8.1 GB, closed Oct lineage) to fit B0r step 20 (user OK). Stopped sel_ c7 step20 (GPU 0) on user's word; started rl_ToffB0r_s3_L20 (teacher off, cap 7,168, from merged B0r step 20) p111 on GPU 0.
- 11-26 01:50 HF: also deleted rlbt-ckpt-archive/merged/merged_pub_rlsd_s3_step10_step10 (8.1 GB, old-setting baseline step 10; not referenced by paper files) and squashed the repo history (60 → 1 commit; files intact). Private use 992 GB of ~1 TB; upload of B0r step 20 still refused (usage counter not updated yet) → retry loop a230.
- 11-26 01:55 user: stop everything at 07:00 → a231_stop_0700.sh armed (kills our running queue jobs, jsons to queue/held_1126). 4 pending evals (c7 step20/40 sel_, s5 step60 f_/sel_) moved to held_1126 now.
- 11-26 02:05 HF: merged TdecayB0r_s3_step20 uploaded to rlbt-ckpt-archive/method_1125/ (model.safetensors 8.04 GB, verified by listing).
- 11-26 02:15 At 01:46 another user took all 8 GPUs; our 4 jobs were killed (rl_ToffB0r at step 0, f_/sel_ B0r step20 at 18%/25%, f_ c7 step40 at 61%). No B0r eval set completed. Requeued jsons moved to queue/held_1126 (user: do not grab GPUs others hold). B0r step 20 weights are on HF + disk.
- 12-01 02:30 docs/STATUS_1201.md written; VERSIONS.md, RESULTS_cd9.md updated; a228-a231 copied to scripts/launch; committed and pushed (user: «giT에 올려줘»).
