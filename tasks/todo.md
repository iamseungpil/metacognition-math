# RLBT todo (rewritten 2026-12-16, after the local GPUs were vacated; older plans: docs/archive/todo_archive_1205.md)

State and how to continue on another GPU service: top of `docs/INTENT.md`. Results: `docs/LEARNING.md`. Ledger: `docs/RESULTS_cd9.md`.
12-16 09:45 KST: all jobs stopped by the user's word, GPUs 0-7 empty. Waiting jobs are kept in `queue/held_1216_vacate/` (283 pending, 8 running at the stop). Nothing runs now.

## 0. 지금 어디까지 왔나 (한 화면)
| 실행 | 표 행 (`scripts/exp/experiments.tsv`) | HF 버전 폴더 | 마지막 저장 스텝 |
| --- | --- | --- | --- |
| RLSD | `rl_W_rlsd_s3_L200` | `RLSD` | 200 완료 |
| GRPO | `rl_W_grpo_s3_L200` | `GRPO` | 200 완료 |
| RLBT v1 | `rl_W_rlbt_s3_L200` | `RLBT_v1_cont_coef1to025` | 200 완료 |
| RLRT | `rl_W_rlrt_s3_L200` | `RLRT` | 190 (196 에서 멈춤) |
| SDPO | `rl_W_sdpo_s3_L200` | `SDPO` | 180 (188 에서 멈춤) |
| OPSD | `rl_W_opsd_s3_L200` | `OPSD` | 170 (173 에서 멈춤) |
| RLBT v2 | `rl_Wmix_rlbt_s3_L200` | `RLBT_v2_mix_decay30_to_grpo` | 30 (32 에서 멈춤) |
| RLBT v3 | `rl_W2s_rlbt20grpo_s3_L180` | `RLBT_v3_2stage_v1step20_then_grpo` | 시작 전(큐에서 대기 중 멈춤) |

결과(5세트, 문제당 4개, 시드 하나, 학습 전 .453): 모든 방법의 높이는 .52 ~ .53 으로 같고, RLBT 는 그 높이에 스텝 20 에 닿는다(RLRT 는 80 ~ 100, RLSD 는 200). RLBT v1 은 지키지 못한다(스텝 100 .490, 200 .477). 판정(16개) 스텝 20: RLBT .528 · RLRT .468 · RLSD .456 · GRPO .449; 스텝 60: .517 · .489 · .456 · .459.

## 1. RLBT 세 버전 — 무엇이 다르고, 코드는 어디 있나
남은 문제는 하나다: **스텝 20 에 올린 높이를 200 까지 지키는 RLBT.** v2 와 v3 이 그 후보다.

| | v1 (완료) | v2 (스텝 30 까지) | v3 (시작 전, 추천) |
| --- | --- | --- | --- |
| 생각 | 교사를 약하게 끝까지 둔다 | 교사를 줄이는 만큼 문제를 풀이 전체 GRPO 로 옮긴다 | 교사로 20스텝, 그 뒤는 한 번에 풀이 전체 GRPO |
| 교사 무게 | 스텝 1 ~ 10 은 1, 그 뒤 .25 | 1 → 0, 30스텝 직선 | 스텝 1 ~ 20 은 v1, 그 뒤 없음 |
| 학습하는 글 | 고정된 첫 풀이 뒤의 이어쓰기만 | 섞임: round(λ·32) 문제는 이어쓰기, 나머지는 풀이 전체 | 스텝 21 부터 풀이 전체만 |
| 코드 | `scripts/exp/rlbt.sh` + `mc/` | 같은 코드, 스위치 `PFX_OPSD_DECAY=30 PFX_MIX=1 PFX_CAP=7168 COEF_B=1` (`mc/train_hook.py::teacher_lam · mix_keep`, `mc/trainer.py::mix_rows`) | 새 코드 없음: 대조군 GRPO 와 같은 공개 코드 명령, 시작 모델만 v1 스텝 20 |
| 실행 | `bash scripts/exp/train.sh rl_W_rlbt_s3_L200 --submit` | `bash scripts/exp/train.sh rl_Wmix_rlbt_s3_L200 --submit` | `bash scripts/exp/train.sh rl_W2s_rlbt20grpo_s3_L180 --submit` |
| 아는 것 | 먼저 오르나 내려감 | 스텝 20 .534 (v1 .524 와 같음). 스텝 22 부터 답의 36 ~ 54% 가 학습 상한 20,480 에서 잘림, 스텝당 3시간. 잘리지 않은 답의 정답률은 약 .9 로 일정 | 옛 설정(12-07, Q2F)에서 같은 방식이 유지됨(.549 → .555); 섞으며 넘긴 11-22 실행은 스텝 40 에 −2.6 |

v3 의 시작 모델: `models/merged_W_rlbt_s3_step20_pubfix` = HF 맨 위 `W_rlbt_s3_step20/` 의 가중치 + 기준 모델의 토크나이저 파일 + `config.json` 최상위에 `"rope_theta": 5000000`. **이 한 줄이 없으면 공개 코드 환경(transformers 4.57)이 위치 인코딩을 10000 으로 읽어 학습이 깨진다(12-06 에 한 번 겪음).** 만드는 법은 원장 12-16 줄에 있다.
평가 이름: v3 의 `pub_W2s_grpo_s3_stepK` 는 전체 스텝 20 + K 이다.

## 2. 다음 GPU 에서 할 일 (순서대로)
- [ ] **v3 시작**(GPU 1장, 스텝당 약 2.5시간에서 시작해 빨라짐). 스텝 1 확인선: 학습 정답률 ≥ .5, 엔트로피 < 1 (깨지면 위의 rope_theta 를 먼저 의심).
- [ ] v3 통과선: 넘긴 뒤 20 · 40스텝(전체 40 · 60)의 5세트 점수가 시작 모델(.524, 4개 표본)보다 1.5점 넘게 낮지 않음. 통과하면 200 까지, v3 을 본 방법으로.
- [ ] v2 스텝 30 저장분의 시험 평가(5세트, 4개): 학습 정답률 하락이 잘림 탓인지 확인. .52 이상이면 v2 도 살아 있음 → 스텝 60 까지 이어 감. 낮으면 v2 닫음.
- [ ] v3 도 떨어지면: 풀이 전체 행의 학습 상한을 20,480 → 38,912(시험 상한)로 올린 v3 을 한 번. 대조군과 상한이 달라지는 것을 논문에 적음.
- [ ] RLRT 190 → 200, SDPO 180 → 200, OPSD 170 → 200 (각 GPU 1장, 몇 시간).
- [ ] 판정(문제당 16개): 스텝 100 — RLRT .523 · RLSD .471 은 끝남, RLBT v1 은 2/5 세트 · GRPO 는 4/5 세트(나머지는 `queue/held_1216_vacate/running/`). 스텝 200 은 전부 남음.
- [ ] 곡선(문제당 4개): 네 방법의 스텝 120 ~ 180, GRPO · RLRT 의 스텝 200, SDPO · OPSD 의 스텝 30 이후.
- [ ] 같은 토큰 예산 표(`scripts/exp/an_token_budget.py`) 다시: 12-15 에 채점 시간 초과로 실패.

## 3. 그다음
- [ ] 분석 실험 세 개, 각 20스텝: 교사 없음(`rl_W_ctrl_s3_L20`) → 첫 풀이도 보는 교사(`rl_W_same_s3_L20`) → 위약(`rl_W_placebo_s3_L20`).
- [ ] RLBT 답 글 읽기(표본 10개 이상). 12-14 측정: 대조군은 첫 답 뒤에 같은 박스를 반복(답 하나에 260 ~ 440개, 상한 도달 15 ~ 26%), RLBT 는 첫 답 앞 풀이가 두 배 → 길이 비교는 첫 답 앞 · 뒤로 나눠 적음. 학습 기록의 «반복 표시»(256 중 97 ~ 210)가 실제 반복인지도 함께.
- [ ] 논문에 적을 차이 목록(INTENT 0-4): v1 은 교사를 .25 로 끝까지 둠; v3 은 «교사 20스텝 뒤 GRPO»(RLRT 의 «30스텝 뒤 GRPO»와 같은 틀).
- [ ] 모델 크기(1.7B · 8B), 코딩: GPU 가 남으면. 통과선에 사용자 답이 먼저.

## 4. 코드 정리 (GPU 없이 가능)
- [ ] `scripts/exp/an_train_curve.py` 에 v2 · v3 더하기. 평가 · 대기 진입점(a266 · a267 · a268)을 `scripts/exp/` 로.
- [ ] 공개 코드 런처(`scripts/exp/control.sh`)의 저장 간격 10스텝 고정을 손잡이로(느린 실행에서 첫 점이 하루 뒤에야 나옴).
- [ ] mc/ 의 닫힌 스위치 약 450 ~ 550줄 지우기(정리 전후 같은 명령 · 같은 스텝 1 지표).
  - [x] 12-16: `PFX_RLSD` · `PFX_RLSD_EPS` 지움(115줄). CPU 테스트와 v2 `--dry-run` 출력은 같음. **스텝 1 지표는 GPU 에서 아직 안 봄** — 다음 RLBT 실행의 스텝 1 을 기준 행과 대조.
- [x] 12-16 경로 한곳 관리: `configs/paths.yaml`(+ `paths.local.yaml`) · `scripts/exp/paths.py` · 내려받기 `scripts/exp/hf_fetch.py` · 문서 `docs/CHECKPOINTS.md` · `docs/STRUCTURE.md`. 원래 서버의 명령은 그대로.
- [x] 12-16 생각 모드 형식(`MC_THINK=1` 일 때만): 생각 안 = 첫 시도, `</think>` 뒤 = 최종 답(`mc/grade.py` `first_spans` · `answer_part`). 공개 코드 런처는 `PUB_THINK=true` 면 같은 채점, 평가는 T .6 · top-p .95 · 폴더 꼬리표 `t`.
- [ ] 생각 모드 사전 확인(GPU 없음): `python3 scripts/exp/an_think_format.py q17=<1.7B 생각 답안> q8=<8B 생각 답안>` — `box_in_think` 가 낮으면 RLBT 행이 모자라고, `rest_frac` 이 작으면 이어쓰기가 배울 구간이 짧다. 결과를 보고 1.7B · 8B 실험 행을 쓴다.

## 사용자 답 대기
- [ ] 다음 GPU 서비스의 카드 종류와 장수(학습은 카드당 66 ~ 80 GB).
- [ ] 이 기계의 `/hdd_data` 가 남는가(옛 체크포인트 약 2.7 TB 와 평가 원본은 HF 에 일부만 있음).
- [ ] AMC23 · MATH500 을 판정에 더할지, 모델 크기 · 코딩 통과선.
- [ ] (사용자) W&B 키 바꾸기, 옛 HF 토큰 지우기.
