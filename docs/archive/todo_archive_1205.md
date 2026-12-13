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
- 12-01 21:01 user «바로 올려주고»: B0r step 20 eval started outside the queue with new a232_one_set_eval.sh (one set per generate call): GPU 3 aime24→aime25→hmmt25, GPU 6 aime26→hmmt26→hdev; logs logs/a232_B0r_gpu{3,6}.log. held_1126 f_/sel_ B0r jsons must NOT be released (would duplicate).
- 12-01 23:10 B0r step 20 AIME26 (k16): .671 (old B0 .700, RLRT s60 .683; tok/row 19.0k vs 18.3k). One set, 30 problems: within noise.
- 12-01 23:20 user «그렇게 진행해줘» (fix data order, queue cleanup, workers on GPU 0-7 incl. 1):
  - mc/trainer.py: pfx_sampler -> SkipSampler, env PFX_DATA_SKIP (first epoch drops its first N draws; in WORKER_ENV_KEYS). CPU check: skip 640 = B0 draws 640.., epoch 2 identical, 17 batches in epoch 1.
  - Stopped stale waiters a171_selwatch (11-05, 8 procs) and a220b TdecayL20k100W20 (closed axis). Moved 21 held_*/hold* folders to queue/held_archive/ (nothing deleted). Removed queue/STOP (set 11-26).
  - Submitted Q2 arms from B0r step 20 (local steps 10/20/40 = global 30/40/60): rl_Q2A_toff7k_s3_L40 p112 (teacher off, cap 7k, skip 640), rl_Q2B_toff20k_s3_L40 p111 (teacher off, cap 20k, skip 640), rl_Q2C_grpo20k_s3_L40 p110 (full-solution GRPO, a176, cap 20k).
  - a233_q2_eval_wait.sh (x3) submits ev_<arm>_s3_step<N>_<set> (a232b, one set per job, p120) when each checkpoint is saved.
  - Started /hdd_data/seungpil/tools/gpu_borrow8.py (GPUs 0-7: start a worker after 4 free min; requeue our jobs killed by a signal). Log scratch/logs/gpu_borrow.log.
  - Judgement (5-set test, ref: B0 step 40 = .529, B0r step 20 = pending): an arm "holds" if global 40 and 60 both >= .55; "rises" if both > .575.
- 12-02 01:33 B0r step 20 AIME24: .717 (old B0 .727, RLRT s60 .706). So far 2 sets: B0r −1.0 / −2.9 vs old B0.
- 12-02 03:07 B0r HMMT26 .375 (old B0 .398, RLRT .407). 3 sets: B0r −1.0/−2.9/−2.3 vs old B0. 03:00 Q2 A,B started GPU 2,4; C failed (tokenizer extra_special_tokens list vs sdanalysis transformers) -> built models/merged_TdecayB0r_s3_step20_pubtok (base tokenizer symlinks, as the 11-22 A20 run did) and resubmitted C.
- 12-02 06:44 B0r AIME25 .590 (old B0 .613). 4 sets paired vs old B0: see chat (pooled CI).
- 12-02 08:33 B0r hdev .674 (old B0 .674). Pooled 4 test sets vs old B0: −2.1 [−3.6, −0.7] (eval-noise CI only; a real run-to-run gap).
- 12-02 12:57 B0r step 20 FINAL: hdev .674, test .548 (5 sets) vs old B0 .563 (hdev .674). Two-run mean .556. RLRT s60 .562.
- 12-02 Q2A step10 (global 30) 6 sets: [exited with code 0]. Same 4 sets vs B0r step 20: global 30 +0.0 [-1.9,+1.9], global 40 -1.0 [-2.9,+0.8]; old B0 20->40 -3.5 [-5.6,-1.5].
- 12-03 02:35 user: GPU 0 is for another experiment -> stopped our idle worker on GPU 0 (no job on it), gpu_borrow8 replaced by gpu_borrow7.py (GPUs 1-7). Lesson repeated: pgrep -f matched my own shell (file name in the same command).

## 12-03 plan (user approved 12-03): raise or hold the step-20 peak with the blind teacher
Intent: find a setting that keeps or raises the peak (.55-.56). One variable per arm, all from B0r step 20, K=32, GPUs 1-7.
- [x] C training stopped at global 40 (approved); json -> held_archive/stopped_1203; C step-40 hmmt26 eval -> p104.
- [x] P1 submitted p115 `rl_Q3P1_tnew20k_s3_L10` (teacher = frozen B0r 20, blind, coef .333 -> 0 in 10 steps, cap 20k, skip 640). Control = B.
- [ ] P2: new first attempts by B0r 20 (a224 pipeline copy, MAXP 9000) -> 10 steps blind teacher. p114.
- [ ] P3: from scratch, cap 20k, teacher x3, 20 steps. p113. Control = B0W20.
- [ ] Scripts: train.sh / eval.sh / watch.sh + experiments.tsv (opus subagents in parallel, opus review loop until 0 issues).
- [ ] Analyses (no GPU): same-token-budget comparison; share of mixed / all-truncated groups.
- [ ] Eval rule: screen hdev + AIME24 (p130) -> confirm other 4 sets (p105) only if hdev >= +1 pt and mean length <= 25k.
- [ ] docs/INTENT.md.
- 12-03 04:20 P2 data chain started (a234, MAXP=17000 PB=17408, p114). Reason: with MAXP 8600 only ~200-280 rows survive (B0r's first answer comes late, median 11.8k tokens) and they lean to short first attempts. R2's OOM = prompt 16.6k + response 20,480 (seq ~37k) in actor backward. Training cap for P2 is decided when data is ready: cap 7,168 with MP 17408 gives seq <= 24.6k (below B0's 29.5k, safe); cap 20k needs MAXP 8600 subset.
- 12-03 scripts/exp: train.sh + experiments.tsv (5 rows reproduce queue cmds byte-identical), eval.sh, watch.sh (screen hdev+aime24 p130 -> PASS -> 4 sets p105). watch for P1 running.
- 12-03 P3 submitted p113 rl_Q3P3_coef3_20k_s3_L20 (a235, COEF_A=3 COEF_B=.75; COEF_A=1 lineage = B0W20).
- 12-03 04:40 B step-20 evals re-prioritised: hdev+aime24 p130, other 4 sets p105 (so P1/P2-prep/P3 start before them).
- 12-03 04:55 P1c submitted p115 (a236, MC_TEACHER_PATH = base Qwen3-4B; mc +13 lines, lineage unchanged when unset; 36 tests pass). mc+tests = 5,039 lines > 5,000: remove closed-axis code next. watch.sh running for P1, P1c, P3.
- 12-03 rule: when a new arm's training is pending, it goes before the control's screen evals; screen-first applies to the new arm's own checkpoints.
- 12-03 05:50 C global 40 (4 sets aime24/25, hmmt25, aime26): .606 vs B0r .592 (+1.4), global 30 .610; hdev global 30 .676 (B0r .674); tokens 18-24k, not growing. Verdict: holds (no rise 30->40). Rule met -> C requeued (p110) to continue to global 60 from the saved step.
- 12-03 08:50 B global 40 screen: hdev .670 (base .674, pass line .684) aime24 .727 (+1.0), tok 14.6k/15.8k -> holds, no rise (screen FAIL; other 4 sets stay at p105). P1 step 2 = B step 2 on the same problems (reward .504 vs .535, length 13.5k vs 13.0k, clip .258 vs .215): no split yet. P1c at step 1 (.699, 10.7k).
- 12-03 13:40 disk 85% -> removed 59 merged models under scratch/models (duplicates of keep_hedge/<name>/actor, all 6 evals done, not referenced by queue/running jobs; re-mergeable with mc.probe --merge_only). Cause of growth: 4 new runs x 47 GB + keeper copies (keep_hedge 1.3 TB, 76 checkpoints).
- 12-03 14:40 dedupe: removed 23 run-folder global_step dirs (finished runs) whose actor weights are byte-identical (md5 of last 8 MB + size) to keep_hedge copies; 8 skipped (unfinished or running lineage), 9 unique run-folder steps kept. Disk 80% -> 77%. keep_hedge has no internal duplicates (76 distinct).
- 12-03 19:00 P1c (old teacher, coef .333 decay 10) global 30 screen: hdev .645 (base .674, -2.9), aime24 .673 (-4.4), tok 9.8k/10k -> FAIL; shorter but worse. P1 (new teacher) step 6: reward .26, len 17.7k, clip .69 (runaway). Conclusion: teacher after step 20 hurts in both directions.
- 12-03 20:00 P2 data ready: 554 rows / 465 problems, wrong-first share .148 (orig .395), prefix median 11.8k tok. Submitted rl_Q3P2_fresh12k_s3_L20 (p114): teacher off (P1/P1c showed teacher after 20 hurts), cap 12,288 + MP 17,408 (total = B's 29.5k, avoids the R2 OOM), keep 10/20, watcher started. Caveat: cap differs from B (20k); few wrong-first rows -> weak signal expected.
- 12-03 20:05 GPUs would idle (P1c, P3 training done): queued base RLBT 20-step seeds 5, 7 (rl_TdecayB0r_s{5,7}_L20, p100) as no-regret filler — needed under any final method.
- 12-03 22:17 P2 (rl_Q3P2_fresh12k) step 1-2: reward .50/.55, length 5.0k/4.9k, clip .21 (cap 12,288), grad norm .125, prompt max 16.4k, memory OK. Healthy; clip .21 to watch. P3 step-20 aime24 .696 (base .717), hdev running. B local-40 evals queued (p120). Seeds 5/7 of B0r running as filler.
- 12-03 22:57 P3 (TdecayB0W20c3) step 20 screen: hdev .699 (base .674, control B0W20 .680), aime24 .696 (base .717, control .696), 11.4k tokens → PASS (first arm to pass). Other 4 sets queued by watcher (p105). Verdict needs the 5-set mean (stop rule: ≥ .575).
- 12-04 queued an_anchor_b4 (p112, inference only, a237_anchor.sh): base 4B, T=1.0, k=8, blind (fresh, 893 problems) vs stored wrong-first (407) vs correct-first (609) prefixes from mc_pfx_hedge_route (overlap both = 123 < 150, so per-condition sets). Headline = blind - wrong-first, overall and blind > .5; sibling-rate bins as independent check. Out /hdd_data/seungpil/scratch/eval/anchor_b4/.
- 12-04 queued an_anchor_test_b4 (p112, a238_anchor_test.sh): paired anchor on 5 test sets, 67 mixed problems (aime24 18, aime25 14, hmmt25 10, aime26 17, hmmt26 8); (a) existing base k=16 vs (b) own wrong first box vs (c) own correct first box, k=8 cont (T=1.0, cap 20,480). Out /hdd_data/seungpil/scratch/eval/anchor_b4_test/.
- 12-04 queued an_anchor_test_blind_b4 (p112, a238b_anchor_test_blind.sh): fair (a') for an_anchor_test_b4 — same 67 problems, problem only, same sampler as (b)/(c) (mc/probe.py T=1.0, top_p 1.0, cap 20,480, k=8, seed 11); old k=16 T=0.7 (a) kept as reference only. Merge -> /hdd_data/seungpil/scratch/eval/anchor_b4_test/summary_t1.json (a'-b, c-a', c-b, bootstrap CI, per set + pooled, a' <=.5/>.5); skips until a238 b/c exist, rerun on CPU: python scripts/launch/a238b_anchor_test_blind.py merge <O>.
- [x] 12-04 09:15 P1 hdev 선별 평가 중단 (AIME24 .604, 28.0k 토큰 > 25k 상한으로 FAIL 확정; 47%에서 6시간 더 필요). json → queue/aborted/
- [ ] 12-04 an_anchor_test_rlbt20: 닻 67문제를 RLBT 20스텝 모델로 이어쓰기 (H5: 학습이 닻을 얼마나 줄이나)
- 12-04 queued an_anchor_all_b4 (p125, id 1796376361_260ee62f, a239_anchor_all.sh): anchor extended to all 153 test problems. New: a' k=8 on 55 (all-wrong 50 + no-pair 5), b on 54 from base k=16 (50 + 4), c on 1 no-pair; all-right 31: a' k=32 (probe T=1.0), b from one wrong k=32 sample (none found -> listed), c from base k=16. Reuses a238/a238b 67. Out /hdd_data/seungpil/scratch/eval/anchor_b4_all/summary.json (a'-b, c-a', three-way 67; per set, pooled, a' bins, bootstrap CI).
- [ ] 12-04 rl_Ctrl0_s5/s7_L20: 교사 없음 대조 시드 5, 7 (대조군 한 시드 문제); 끝나면 20스텝 5셋 평가 제출
- [ ] 12-04 회복 비율 비교(4.1): an_anchor_all_b4 끝나면 같은 선택(sel)으로 RLBT20·C40·RLRT60·RLRT20·GRPO전체100·GRPO이어쓰기80·RLSD40 모델 이어쓰기 (keep_hedge_m 이름으로 병합, 새 스크립트 a241; 실행 중인 a238c 는 수정 금지)
- [ ] 12-04 rl_S1wrong_s3_L20 (a240): baseline B0r + only wrong-first rows sampled (derived mc_pfx_hedge_route_wrongonly.parquet, 470/1190 rows weight > 0)
- [ ] 12-04 rl_S1unif_s3_L20 (a240): baseline + uniform sampling (WKEY=uniform_none)
- [ ] 12-04 rl_S1tcorr_s3_L20 (a240): baseline + teacher KL only on reward-1 rows (PFX_OPSD_ROWS=correct, log [MC][TCORR])
- [ ] 12-04 rl_S1nocut_s3_L20 (a240): baseline + no teacher KL on truncated rows (PFX_OPSD_NOCUT=1)
- [ ] 12-04 rl_S1cap5_s3_L20 (a240): baseline + cap 5,120 (RL_PFX=5120)
- [ ] 12-04 rl_S1k100_s3_L20 (a240): baseline + PFX_OPSD_K=100
- [ ] 12-04 rl_S1placebo_s3_L20 (a240): baseline + teacher sees another problem (PFX_TEACHER_CTX=other, log [MC][PLACEBO])
- [ ] 12-04 rl_S1rcut_s3/s5_L20 (a240b, p104): baseline B0r + PFX_BREAK_CUT=1 (truncated right-first rows x2 again, pre-11-10); compare with old .563 vs fixed .549/.555
- [ ] 12-04 rl_S1asym_s3_L20 (a240b, p104): B0W20 (cap 20,480) + PFX_RIGHT_CAP=7168 (right-first rows > 7,168 = truncated; log [MC][RCAP])
- [ ] 12-04 rl_pub_r20kw_rlrt_s5 (a176, p104, queue 1796391269_b5df5efc): RLRT baseline seed 5, 60 steps, keep 10/20/40/60; same as r20kw_rlrt_s3 otherwise (~71 min/step, ~70 h)
- [ ] 12-04 rl_Q2C_grpo20k_s5 (a176 via scripts/exp/train.sh, p104, queue 1796393229_7c5f06d6): seed 5 of Q2C (full-solution GRPO from B0r step 20, cap 20,480, 40 local steps); init models/merged_TdecayB0r_s5_step20_pubtok (new symlink dir = merged s5 step-20 weights + base tokenizer, as s3). Only MODEL_PATH and SEED differ from s3. Evals: start `setsid nohup bash scripts/launch/a243_q2_eval_wait_seed.sh Q2C_grpo20k 5 pub:q2c_grpo_s5 >> /hdd_data/seungpil/scratch/logs/a243_q2_eval_wait.log 2>&1 < /dev/null &` (= a233 with seed arg; ev_Q2C_grpo20k_s5_step{10,20,40}_<set>, p120).
- [ ] 12-04 an_anchor_all_q17 / an_anchor_all_q8 (a243_anchor_size.sh MN=q17k|q8k, p101): anchor on all 153 test problems for untrained thinking 1.7B / 8B; a238+a238b+a239 code via a243_anchor_size.py (constants only); base = f_<MN>_base k=16 (all 5 sets exist); MC_THINK=1, MC_PREFIX_BUDGET=18432 (window 40,960). Output eval/anchor_<MN>_all/{mixed,all}.
- 12-04 note: a wrong dry-run (PRINT_CMD=1 applied to cd, not to a176) started the Q2C s3/s5 trainer outside the queue for ~2 min; it OOM'd on GPU 0 and was stopped; q2c_grpo_s3 checkpoints intact (latest 40); its failure lines are appended to logs/pub_q2c_grpo_s3.log (after 12-04 23:06); s5 leftovers removed. Queue ids: an_anchor_all_q17 1796393840_928c8eb6, an_anchor_all_q8 1796393840_ef57a1d1.
- 12-04 1.7B thinking RLBT / no-teacher failed at start (11-18) = data bug, not config: a211_weighted.py --maxp measured the chat prompt only, not prompt + extra_info.prefix, so pm893_q17k_B_train_maxp20224.parquet kept all 1,182 rows and mc/trainer.py check_prompt_lengths refused 80 rows > 20,224 (max 24,541). Fixed file (CPU, a244_maxp_fix.py, trainer's own length): /hdd_data/seungpil/scratch/data/pm893/q17k/pm893_q17k_B_train_maxp20224t.parquet = 1,102 rows (dropped 80, 51 of them wrong-first; wrong-first share .445 -> .431), passes check_prompt_lengths (max 20,167). No mc change. NOT queued (user 12-04: our method on other sizes waits for the 4B method).
- [ ] (held) 1.7B RLBT stage 1, when allowed: /hdd_data/seungpil/envs/simplerl/bin/python scripts/local/gpu_queue.py submit --name rl_pm893_q17k_r20k_B_s3_L20 --priority 83 --need-mb 75000 --cmd "CTX_POLICY=cutprefix RL_PFX=20480 DATA_OVERRIDE=/hdd_data/seungpil/scratch/data/pm893/q17k/pm893_q17k_B_train_maxp20224t.parquet N_GPUS=1 JOBNAME=rl_pm893_q17k_r20k_B_s3_L20 MN=q17k MODE=B SEED=3 LSTEPS=20 bash /hdd_data/seungpil/scratch/analysis/u_checks_0925/a211_train20k.sh"   (no-teacher: same with MODE=pfx, name ..._grpopfx_s3_L20, p78). Evals: add target keep:/hdd_data/seungpil/scratch/checkpoints/keep_pm893_q17k_r20k:pm893_q17k_r20k_B_s3:10,20 to a244_size_eval_wait.sh.
- 12-04 queued dp_a244_q8k_data (p82, 1796395147_6deefc30, a244_q8k_data.sh, 1 GPU, sequential box/screen): 8B pool has only 720 eligible problems (select_short.json; all 6,400 generated) -> ALLOW_SHORT=1 uses them. Output /hdd_data/seungpil/scratch/data/pm893/q8k/pm893_q8k_B_train_maxp20224t.parquet + pm893_q8k_pub_train_w3200_maxp20224t.parquet. At the end it moves the held smoke pairs to pending.
- 12-04 smoke pairs (2 GPUs, a244_q8k_smoke.sh, held in queue/held_1204_q8k_smoke until data): smk_a244_q8k_grpo p81, smk_a244_q8k_rlrt p81, smk_a244_q8k_B p80 (RLBT stage A 2 steps; smoke only, no training).
- [ ] 8B full runs (NOT queued; after smokes pass): bash /hdd_data/seungpil/scratch/analysis/u_checks_0925/a171_submit_pair.sh rl_pm893_q8k_r20kw_grpo_s3 <P> 75000 "export STEPS=100; cd /hdd_data/seungpil/scratch/analysis/u_checks_0925 && MODEL_PATH=/hdd_data/seungpil/scratch/models/Qwen3-8B N_GPUS=2 PUB_DATA=/hdd_data/seungpil/scratch/data/pm893/q8k/pm893_q8k_pub_train_w3200_maxp20224t.parquet LPFX=pm893_q8k_r20kw_ KEEP_STEPS='20 40 60 100' RLRT_EPS=0.5 PUB_THINK=true RESP_LEN=20480 A130_EXTRA='actor_rollout_ref.actor.self_distillation.full_logit_distillation=False' ARM=grpo SEED=3 bash a176_pub_train.sh"  | RLRT: same with ARM=rlrt and A130_EXTRA='actor_rollout_ref.actor.entropy_from_logits_with_chunking=True actor_rollout_ref.actor.entropy_checkpointing=True', name rl_pm893_q8k_r20kw_rlrt_s3 | RLBT (held by user): bash /hdd_data/seungpil/scratch/analysis/u_checks_0925/a171_submit_pair.sh rl_pm893_q8k_r20k_B_s3_L20 <P> 75000 "CTX_POLICY=cutprefix RL_PFX=20480 DATA_OVERRIDE=/hdd_data/seungpil/scratch/data/pm893/q8k/pm893_q8k_B_train_maxp20224t.parquet N_GPUS=2 JOBNAME=rl_pm893_q8k_r20k_B_s3_L20 MN=q8k MODE=B SEED=3 LSTEPS=20 bash /hdd_data/seungpil/scratch/analysis/u_checks_0925/a211_train20k.sh"
- [ ] 12-04 eval waiter a244_size_eval_wait.sh (not started): default targets = 1.7B GRPO/RLRT controls steps 20,40,60,100 -> ev_pub_pm893_q17k_r20kw_<arm>_s3_step<s>_<set> (a232b, MC_THINK=1, p76). Start: setsid nohup bash scripts/launch/a244_size_eval_wait.sh >> /hdd_data/seungpil/scratch/logs/a244_size_eval_wait.log 2>&1 < /dev/null &
- 12-05 decline analysis (CPU, /hdd_data/seungpil/scratch/analysis/decline_1205/, fig docs/figs/decline_1205.png): hypothesis 'decline = longer/more truncated continuations' NOT supported — after step 20 the declining continuation arms get SHORTER and LESS truncated (Q2A train cut .72->.23, test tok 21.9k->12.7k, test trunc .14->.02, acc .548->.492); stage 2 Q2C keeps test length ~21k and holds .550-.563. acc5 vs test tok r=.81 (n=30), vs test trunc r=.24 (B0r-s3 lineage .91). Counter-example: B0W20 steps 60-100 decline with rising test trunc .07->.18. Test-time revisions rise in declining cap-20k runs -> loss is in the first-pass solve, not the fix habit.
- [ ] 12-05 rl_S1xmask_s3_L20 (a246 -> a78s, p103, 1796470034_60063a8a): baseline B0r + PFX_TRUNC=mask (truncated rows out of outcome loss, group stats, token-mean denominator; teacher KL on them stays)
- [ ] 12-05 rl_S1xsymclip_s3_L20 (a246, p103, 1796470034_36dc7db2): baseline + CLIP_HIGH=0.2 (symmetric .2/.2)
- [ ] 12-05 rl_S1xfixnorm_s3_L20 (a246, p103, 1796470034_63fa4abf): baseline + CONFIG_NAME=a246_fixnorm (seq-mean-token-sum-norm, /7168; also scales stage-B step by mean_len/7168)
- [ ] 12-05 rl_S1xnostd_s3_L20 (a246, p103, 1796470034_e6a0af33): baseline + CONFIG_NAME=a246_nostd (norm_adv_by_std_in_grpo=false)
- [ ] 12-05 screen waiter a245b (not started; S1x*_step20 -> aime24/25/26, no arm limit, exits after 72 h). Start: setsid nohup bash scripts/launch/a245b_arm_screen_wait.sh >> /hdd_data/seungpil/scratch/logs/a245b_arm_screen_wait.log 2>&1 < /dev/null &
- [ ] 12-05 rl_S1xwide_s3_L20 (a247 -> a78t, p103, prepared, NOT submitted): baseline B0r with data = mc_pfx_wide_route (all 5,757 pool rows, pool sample_weight, route_blind = a117 hedge flag)
- [ ] 12-05 rl_S1xpair_s3_L20 (a247 -> a78t, p103, prepared, NOT submitted): baseline B0r with data = mc_pfx_pair_route (1,128 problems x 1 wrong + 1 right, weights re-normalised 50:50 in file)

## 12-05 a249 S1ypair20 (prepared, not submitted)
- [x] data mc_pfx_pair893_route.parquet (scripts/launch/a249_data.py): 893 problems, per-problem share == baseline (max diff 0), 1,518 rows
- [x] launcher a203t_ablate_keeps.sh (a203 + S1_KEEPS + PRINT_CMD) + scripts/launch/a249_arm.sh; dry-run diff vs B0W20 = data/lineage/steps/keeps only; ref python cmd == 11-11 log
- [ ] submit (user OK): ARM=S1ypair20, priority 103, need-mb 70000

---

## 12-06 ~ 12-11 고점 올리기 계획 (12-13 에 todo.md 에서 옮김; 닫음)

# RLBT todo (rewritten 2026-12-06; older plans: tasks/todo_archive_1205.md)

Plan and reasons: `docs/INTENT.md`. Results: `docs/LEARNING.md`. Before a new arm: grep `docs/TRIED_AXES_1205.md` + ledger.
Goal: RLBT beats RLRT under equal conditions (893 problems, cap 20k, teacher off by step 30, 60 steps). Sub-goals: hold, raise the peak.

## 1. First-attempt conditions (only free variable; INTENT §4, D1–D4)
- [ ] D1 swap test (a248; eval only): sw_swap_base / sw_swap_rlbt20 / sw_swap_cont60 → eval/swap_sel/table.txt. Memorising = B changes right answers more than F, D recovers less than E (≥ 7 points).
- [ ] D2 paired first attempts: rl_S1ypair20_s3_L40 (a249; 893 problems, shares fixed, 20k, keeps 20/30/40). Baseline B0W20 .531/.503 at 20/40.
- [ ] D3 all stored first attempts per problem: rl_S1yrot20_s3_L40 (a251; 2,704 rows). Same baseline.
- [ ] Evals for S1y* steps 20/40 on 5 sets + hdev: waiter a251_eval_wait.sh (running).
- [ ] If D2 or D3 passes (20: ≥ .557, or 40 within −1.5 of 20): fill the 330 unpaired problems with new sampled attempts; D4 re-screen p_succ with the step-10 model; then teacher ×3 and cut penalty once each on the new data.
- [ ] If the result is unclear: rerun the 20k baseline on today's code (B0W20 ran 11-11).
- [ ] Stop rule: D2 and D3 both fail → close the axis; method = current stage 1 (20 steps) + full-solution GRPO.

## 2. Hold (stage 2) and controls
- [ ] Stage 2 seed 5 (rl_Q2C_grpo20k_s5): evals global 30/40/60 (waiter a243). Seed 3: .563/.563/.551.
- [ ] RLRT seed 5: step-20 evals running; submit steps 40/60 evals when kept (no waiter).
- [ ] Ctrl0 seeds 5/7 (p100), placebo teacher (p101), K=100 / cap 5k (p96). Uniform-sampling arm held (5th repeat).
- [ ] S1rcut_s3 hmmt sets not queued: closed (s5 failed −1.2); record verdict only.

## 3. Analysis (paper 4.2 / 4.3, all on 5 sets)
- [ ] Recovery after a wrong first attempt, 8 models (an_recover_*, a241).
- [ ] Items of 4.2/4.3 (teacher context table, proposition condition, entropy by decile, length, behaviour counts, example): inventory + jobs by the a250 agent.
- [ ] Decline figure (docs/figs/decline_simple_1205) → 4.3 when the method is fixed.
- [ ] Solution reading (TRIED_AXES §D): gain sits in the first boxed answer; step 60 loses the checking before the first box.

## 4. Fix the method, then sizes
- [ ] Final protocol run: 60 steps, cap 20k, seeds 3/5/7, step chosen on hdev.
- [ ] 1.7B / 8B (thinking mode): anchor probes (p84) → controls (1.7B GRPO/RLRT p80/79; 8B data job p82) → fixed method → same analyses.
- [ ] Open user decisions: 8B on 720 problems; 1.7B controls on the 1,102-row basis; chained error-propagation eval.

## 5. Code
- [ ] Refactor in staging /hdd_data/seungpil/tmp/refactor_1206 (one entry train.sh + experiments.tsv, closed switches removed) → Fable review → apply by mv.
- [ ] After queued jobs that use them finish: delete old launchers (a240/a246/a247/a249/a251 arm scripts, external a78r/s/t, a203/a203t).

## Review
- 12-05: masked-cut-rows arm and uniform arm were repeats of 11-07 / 11-02..11-10 runs → held. Tried-axes table now exists.
- 12-05: decline = shorter solutions (r .81 with test tokens), not truncation. Stage 2 keeps step-20 behaviour, adds nothing new.

## 12-06 추가 (규칙 7-1 적용)
- [ ] 2단계 학습 보상 이상(.03–.14 대 기준 .60–.70) 원인 확인 — 진단 작업 diag_q2c. 끝날 때까지 «2단계 유지» 판정 보류
- [ ] 바꿔 넣기 시험 세 모델(기준 / 스텝 20 / 60) — 집계 코드는 한 묶음을 손으로 다시 계산해 맞춘 뒤 판정
- [ ] 첫 풀이 학습 3건(같은 코드 기준 / 짝 / 돌려 쓰기): 시작 직후 스텝 1 지표를 기준 줄과 비교(신호 묶음 ≈ 13/32, 잘림 ≈ 40/256, 보상, 길이, 엔트로피)
- [ ] 정리된 코드(스테이징) → Fable 검토 → 적용. 7-2 표의 줄마다 충족 여부
- [ ] 12-06 14시: 교사 1→0 직선(7k) — 있는 모델 5셋 평가 + rl_S1zdec20_s3_L20; 세 셋 ≥ .659 → 5셋
- [ ] 화면 실험 판정(짝 5셋, 돌려 쓰기, 상위 100/8, 세기 ×3/×0.5) → 모두 ±1.5 안이면 «1단계 신호 조정» 닫음
- [ ] 2단계(Q2F) 스텝 10 평균 잘림·5셋 → 섞기 실험 결정; 빈 첫 풀이 행 CPU 확인
- [ ] 대조 RLRT 시드 5 재개(스텝 30→60), 스텝 40/60 평가
- [ ] 섞기 실험(rl_S1zmix) 스텝 1 지표 확인(첫 풀이 행 ≤ 7,168, 잘림, 비율) → 스텝 20 세 셋 → 40/60 유지 판정; 11-22 섞기 스텝 40 5셋(≥ .522)
- [ ] 보상 가중 세 실험(klrw / rw / rwe5) 스텝 1 지표 → 스텝 20·40 평가 제출 → 판정(원장 12-06 21시 줄)
