# Korean paper doc update, 2026-10-30 (Docs TEz9Y5..., rev 340 -> 363)

Backup of rev 340: `/hdd_data/seungpil/tmp/kodoc/backup_rev_before_1030.md`. Final text: `/hdd_data/seungpil/tmp/kodoc/after_1030.md`.
Edited in place, section by section. Old comment threads on replaced blocks were detached (kept open), not resolved.

## Section -> what changed
- Title: dropped «Pitfall을 해결하는» (overclaim). New: «첫 시도를 가린 자기 교사로 하는 self distillation». Revert if the lead wants the old title.
- Abstract: first four sentences kept. New tail: B definition, «without answers» meaning, +10.8 pp [+7.2,+14.8] vs same-seed GRPO+prefix, unblinded teacher = no gain, PMI-graded (not selective) flattening, gain from first answer, 100-step main table marked 【대기】.
- 1 Intro: kept paragraphs 1-2 (ref 4.2 -> 4.3). Rewrote paragraphs 3-6 (blind teacher + gold only in reward/problem filter; «PMI에 비례한 평탄화»; short result with .449/.453/.556/.444; 4 contributions incl. unblinded control).
- 2 Related: OPSD removed from the compared set; partial blinding noted; entropy-matched GRPO promise removed (stated as limit); new paragraph on prefix RL (PrefixRL, Prefix-RFT, Off-Context GRPO).
- 3.1: first attempt a, reward shaping, 1,190 rows / 893 problems, weighted sampling (39% rows, 53% mass), prefix ~5.7k, cap 7,168, shaping applies to GRPO+prefix too.
- 3.2: exact top-32 forward-KL loss (latex), k_i, beta_s = 1 (s<=10) then 0.25, frozen pi_0, precise meaning of «without answers».
- 3.3: u -> a; gradient p_theta - p_T-hat; fourth caveat (blinding is partial: 74% restate); OOD-teacher alternative and shuffled-first-attempt placebo (not run).
- 4 intro/setup: data note (hedge balance built for routing); Table 1 common settings; Table 2 per-method teacher context and teacher weights (SDPO EMA .05, RLSD sync 10, RLRT live shared, B frozen); length accounting; main control = GRPO+prefix.
- 4.1: intent -> method -> table -> result -> reading rule. Table 3 (8 rows, 【대기】 cells, base row filled), Fig. 1 placeholder, Table 4 «두 번째 모델 (Gemma 4, 대기)».
- 4.2: Table 5 (20-step controls with paired-bootstrap column), Table 6 (PMI map), Table 7 (token-matched majority vote), pass@16, compute (short), Fig. 2 and 3 placeholders. Cause = blinding; gold adds nothing; length control pending.
- 4.3: Table 8 (first vs final box), Table 9 (first-box position, check words), Table 10 (restate rate + injection, B pending), Table 11 (shading categories, confirm tokens 3.46 -> -0.36), example paragraph, Fig. 4 placeholder.
- 4.4: fair budget (what differs), seed 3 only + guard abort of B s5, test-informed choices list, baseline fidelity (lr, batch, base AIME24 .596 vs 64.4, old public-code SDPO/RLSD below base).
- 5: motivation vs result (first answer, not revision), mechanism limits (OOD teacher, own-text PMI map, leakage, no entropy-matched control), scope/length/cost.
- 6: rewritten to match.
- New appendix: A teacher inputs verbatim, B published vs run values, C pointer to removed items.

## Removed or stale content gone
OPSD and GRPO+EB rows; «teachers all frozen»; seeds 3/5/7; 12,288 for all; Figures 1, 2, 4 (old runs, OPSD/RLSD old bars); old unmatched baseline table; GRPO 60-step .481 and Pair-SFT .525 lines; selective flattening wording.

## Moved out of the body (appendix list, not in the doc)
Routing variant 10-step schedule comparison (.514 vs .461); compute component breakdown (0.165/0.144/1.49/1.64 e18); run names (rl_*, f_*, a1xx); old-implementation OPSD/RLSD numbers; B vs routing hdev (.679 vs .662); distinct-answer counts (4.9 -> 3.3).

## Open items
- B .556 (eval summary, Table 5) vs .558 (re-graded texts, Tables 8-9, bootstrap): stated in 4.2/4.3 intro (<= 0.2 pp).
- Table 3, 4 cells, Fig. 1-3 and Fig. 4 images, injection for B and Pair-SFT, length-forced GRPO, shuffled-a placebo, same-text PMI map, seeds beyond 3: pending.
- Pair-SFT rows in 4.2/4.3 are the older Pair-SFT (other data); shared-data Pair-SFT only in Table 3 (pending).
- Gemma rows use «GRPO + 앞부분 고정» as the control; confirm.
- AIME 2026 / HMMT 2026 held-out test only named as future work.
