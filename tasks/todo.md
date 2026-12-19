# RLBT todo (rewritten 2026-12-19 on KISTI Hangang; older plans: docs/archive/todo_archive_1205.md, git history of this file)

State, results and decisions: top of `docs/INTENT.md`. Results: `docs/LEARNING.md`. Ledger: `docs/RESULTS_cd9.md`. One row per run: `scripts/exp/experiments.tsv`.
Order (user, 12-19): data decision -> 4B main table -> model sizes -> analyses -> other tasks. Runs that use first attempts wait for the data decision; the others fill free GPUs.

## 0. 돌고 있는 것 (12-19 23:30)
| 작업 | 내용 | 단계 |
| --- | --- | --- |
| sp_savetest | 새 저장 방식 시험(4B GRPO 2스텝 + 저장, 1시간 이내) | 운영 |
| sp_eval_main | v3 전체 80 · OPSD 200, 16개 (`v3_80_k16.tsv`, `w200_k16_all.tsv`) | 2 |
| sp_hfup1 | 고른 v3 스텝의 MATH-500; HF 올리기 시험은 성공(18 GB, 1시간) | 2 |

시험이 통과하면(사용자 12-19 «다 돌도록»): 1.7B RLRT 를 136스텝부터, 1.7B GRPO 를 120스텝부터 200까지 이어 돌린다(`run_fast`, 새 저장 방식).

## 1. 데이터 결정 (가장 먼저)
- [x] `rl_Wd_fix_s3_L20` 완료(12-19 03:30). 스텝 20 = .549, v1 대비 +2.8 [−0.5, +5.9]. 16개 평가 진행 중.
- [x] `rl_Wd_wrong_s3_L20`, `rl_Wd_fixmix_s3_L20` 제출(12-19 03:32; `SAVE_FREQ=10` + Ray 시간 초과 900초 — 저장 중 연결 끊김으로 세 번 죽은 뒤 모든 학습 작업에 적용).
- [x] 세 팔의 스텝 10 · 20 을 5세트 4개로 평가, 이 서버의 v1 재실행과 짝 비교(INTENT 표).
- [ ] 결정(사용자): wrong(틀린 첫 풀이 전부) +3.8 [+2.2, +5.4](16개)로 통과선 +2.6 을 넘음. fix +2.4, fixmix +1.0 은 못 미침. 제안 = wrong 과 v1 을 시드 하나 더 20스텝씩 돌린 뒤 확정.
- [ ] 세 팔의 학습 토큰 · 시간을 v1(2,880만 토큰, 1.78시간)과 함께 적는다. v3 의 GRPO 단계와 RLRT 의 합계도 집계(공개 코드 기록 형식에 맞춰).

## 2. 4B 본표 (4.1절)
데이터와 무관(지금 가능):
- [x] 검증 세트로 스텝 고르기: v3 전체 80, RLRT 200, GRPO 200, RLSD 200, v1 60.
- [ ] 고른 스텝의 MATH-500 평가: 200스텝 다섯 방법 · 학습 전은 끝남. v3 전체 80 과 v1 60 이 남음.
- [ ] v3 16개 평가 결과를 `eqstep.py` 표에 넣는다.
데이터 결정 뒤:
- [ ] 데이터가 바뀌면: 새 데이터로 RLBT 20스텝 → 풀이 전체 GRPO(v3 방식) 다시.
- [ ] `rl_W_ctrl_s3_L200` (이어쓰기 GRPO, 200스텝; 스텝 20 은 4.2절 대조에도 씀).
- [ ] Pair-SFT 를 공개 설정으로(`paper_rlbt/s4_1_main/baselines/pair_sft/` 의 a134 를 옮김: 짝 데이터 → 학습 → 평가).
- [ ] «틀린 첫 풀이 뒤» 열 = 4.2절 떠남/지킴 실험과 같은 생성(아래 4).

## 3. 모델 크기 (본표의 1.7B · 8B 묶음)
- [ ] 1.7B RLRT: 약 130스텝에서 곡선을 보고 200 까지 갈지 정한다(완주에는 24시간 작업 2번 더; 사용자 답).
- [ ] 1.7B 학습 전 모델 평가(생각 모드, 폴더 꼬리표 `t`).
- [ ] 1.7B RLBT(v3 방식, 생각 모드 켬, 첫 답을 말한 직후에서 자름): 데이터 결정 뒤, 같은 규칙으로 첫 풀이를 만든다. 첫 20스텝이 통과선(같은 스텝의 1.7B RLRT · GRPO 보다 높음).
- [ ] 8B: 2스텝 시험 → 학습 전 · GRPO · RLRT · RLBT. `OFFLOAD=false` 는 처음 시작할 때만(이어 돌리면 죽음).

## 4. 분석 (4.2 · 4.3절; 4B, 결정된 데이터로 학습한 모델)
코드 정리(GPU 없음, 먼저):
- [ ] 앵커링(a237 ~ a243, `archive/launch_closed_1217/`)을 `paper_rlbt/s4_2_analysis/` 로 옮기며 경로는 `P[...]`, 프롬프트는 base_boxed, R(이어쓰기가 첫 시도에 기대는 정도, 맞게/틀리게 끝난 것 따로)을 더한다.
- [ ] «고치는 비율이 문제별 풀이율을 따라간다»의 계산을 같은 스크립트에서 낸다.
- [ ] 옛 서버 경로와 실행 이름을 한곳으로(`figs_1106.py`, a174, a180, a185, a186, a189, pairctx, make_tables), 그림 환경(matplotlib).
- [ ] 글과 코드 맞추기: 떠남/지킴 표(`esc.py`)와 그 구간(`a180_escape_ci.py`)의 «맞음» 정의, «틀렸다고 알림»은 `a133 --note oracle`, 행동 그림 (a)의 단어 목록, «모든 토큰» = 첫 답 뒤 2,048토큰.
- [ ] 저장소 밖 도우미를 넣거나 지운다: `scratch/data/std3200/v3eval.sh`(병합 후 평가 목록에 추가), 이 세션의 임시 분석(문제 묶음별 이득, 답안 발췌).
GPU:
- [ ] 조건 표(q_a, q_T, R): 학습 전 모델, 데이터 결정과 무관 → 스크립트가 되면 바로.
- [ ] 교사 대조 20스텝: `rl_W_same_s3_L20`, 정답을 보는 교사(행 없음, 추가), `rl_W_ctrl`(위 200스텝의 스텝 20). 위약 `rl_W_placebo_s3_L20` 은 여유가 되면.
- [ ] 떠남/지킴(a133)과 «틀렸다고 알림», 길이 배제(a136 «Wait»).
- [ ] 4.3절: 토큰별 변화(a132) → 예시 그림(a135, a174), 첫 답 직후(a185), 주의(a186, a178); 말투(a139)는 CPU.
- [ ] 넓어짐 배제(역방향 KL, 엔트로피 보너스 GRPO): 우선순위 낮음.

## 5. 다른 과제
- [ ] 어려운 수학 평가(학습 없음): `eval.sh` 에 세트 추가(MATH L5 = `eval_extra_mathl5.parquet`, BeyondAIME, HMMT Nov 2025, BRUMO · CMIMC · SMT 2025) → 학습 전, v3, RLRT, GRPO, RLSD. 제출 전에 명령을 사용자에게 보인다(스크립트 변경).
- [ ] 코딩: 풀 만들기(`archive/launch_closed_1217/a263_code_pool.py` 를 `scripts/code/` 로) → 학습 전 모델의 첫 답 매임 확인(한 번에 쓰는 형식) → `rl_CODE_rlbt_s3_L20`. 설계 `docs/archive/CODE_TRACK_DESIGN.md`.

## 운영 (한강)
- 작업이 끝나면 `scripts/slurm/wait_for.sh` 감시가 알리고, 그 자리에 위 순서의 다음 것을 올린다. 새 종류의 작업은 첫 것이 COMPLETED 된 뒤에 더 낸다.
- 실패: 원인을 먼저 적고 고친다. 같은 실패에 수정 두 번이 안 통하면 멈추고 보고.
- 실행용 복사본(`run`, `run_check`, `run_fast`, `run_sizes`)은 거기서 도는 작업이 없을 때만 `scripts/slurm/freeze.sh` 로 바꾼다.

## 사용자 답 대기
- [ ] 1.7B RLRT 를 200 까지 갈지.
- [ ] 체크포인트를 HF 에 올릴 대상과 방식(용량이 커서 디버그 노드에서 직접 올릴 수 없음).
- [ ] `paths.sh` 의 토큰 자동 불러오기 줄을 뺄지.
- [ ] (사용자) W&B 키 바꾸기, 옛 HF 토큰 지우기.

## 논문 반영 (숫자가 확정된 뒤)
- [ ] 4.1절 본표를 공개 설정 숫자로, 주장 문장은 «같은 높이에 더 빨리 닿는다»로(초록, 서론, 4.1절).
- [ ] 방법 절: 교사 20스텝 뒤 GRPO, 정해진 첫 풀이 규칙. 실험 설정: DAPO 17k 균등, 옛 설정은 부록.
- [ ] 4.2 · 4.3절: 각 실험이 끝나는 대로.
- [ ] 메인 그림: 기존 그림 유지(사용자 12-19; 단순하게 다시 그린 시안은 두 학생의 비교가 빠져 버림). 6% → 53% 는 옛 설정 값이라 새 설정 값으로만 바꿈.

## 검토 (12-19)
- 데이터 비교는 7-1 규칙 다섯 개를 어긴 채 시작했고 기준(이 서버의 v1)과 통과선(+2.6)을 바로잡아 다시 판정함.
- 저장 멈춤: «특정 노드» 가설은 틀림(실패한 적 없는 node0048 에서도 재현). 노드와 저장소 사이 통신이 때때로 막히는 것으로 보여, 학습이 /scratch 를 기다리지 않게 바꿈(`ckpt_stage.sh`).
