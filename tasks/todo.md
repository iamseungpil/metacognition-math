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
