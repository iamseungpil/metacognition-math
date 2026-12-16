# RLBT todo (rewritten 2026-12-15 at the handover; older plans: docs/archive/todo_archive_1205.md)

Current state and how to continue on another GPU service: top of `docs/INTENT.md`. Results: `docs/LEARNING.md`. Ledger: `docs/RESULTS_cd9.md`.
The GPUs of this machine are vacated on 12-15 18:00 KST. Everything below is what remains.

## 1. 먼저
- [~] RLBT 2단계(`rl_W2s_rlbt20grpo_s3_L180`, 12-16 제출): v1 스텝 20 모델 → 풀이 전체 GRPO. 통과선: 2단계 스텝 20 · 40 이 시작 모델(.524)보다 1.5점 넘게 낮지 않음. 스텝 1 확인: 보상 ≥ .5, 엔트로피 < 1.
- [ ] RLBT v2(`rl_Wmix_rlbt_s3_L200`)를 스텝 60 까지 + 스텝 40 · 60 평가(문제당 4개). 통과선: 스텝 40 · 60 이 자기 스텝 20(.534)보다 1.5점 넘게 낮지 않음. 스텝당 약 1.5시간.
- [ ] GRPO(180 → 200) · RLRT(160 → 200) 학습 마치기.
- [ ] 판정 평가(문제당 16개): 스텝 60 의 RLBT v1 · GRPO 나머지, 스텝 100 · 200 의 네 방법.
- [ ] 곡선 평가(문제당 4개): RLSD 스텝 120 ~ 200, GRPO · RLRT 스텝 120 ~ 200, RLBT v1 스텝 120 ~ 180.
- [ ] 본 방법 결정: v1(스텝 20 ~ 80 은 .49 ~ .535, 스텝 200 은 .477) 대 v2. v2 가 유지하면 v2.

## 2. 그다음
- [ ] 분석 실험 세 개, 각 20스텝: 교사 없음(`rl_W_ctrl_s3_L20`) → 첫 풀이도 보는 교사(`rl_W_same_s3_L20`) → 위약(`rl_W_placebo_s3_L20`).
- [ ] SDPO(120 → 200) · OPSD(110 → 200) 와 그 곡선 평가. 둘 다 학습 전보다 낮음(공개값 lr 1e-5).
- [ ] RLBT 답 글 읽기(표본 10개 이상). 12-14 측정: 대조군은 첫 답 뒤에 같은 박스를 반복(답 하나에 260 ~ 440개, 상한 도달 15 ~ 26%), RLBT 는 첫 답 앞 풀이가 두 배 → 길이 비교는 첫 답 앞 · 뒤로 나눠 적음.
- [ ] 논문에 적을 차이 목록(INTENT 0-4). v1 은 교사를 .25 로 끝까지 둠.

## 3. GPU 가 남으면
- [ ] 모델 크기(1.7B · 8B): 통과선에 사용자 답 → RLBT 20스텝 → 통과한 모델만 여섯 방법.
- [ ] 코딩: 이어쓰기 사전 확인의 통과선 먼저.

## 4. 코드 정리 (실행이 없는 동안 가능)
- [ ] mc/ 의 닫힌 스위치 약 450 ~ 550줄 지우기(정리 전후 같은 명령 · 같은 스텝 1 지표).
- [ ] 평가 · 대기 진입점(a266 · a267 · a268)을 scripts/exp/ 로. `an_train_curve.py` 에 RLBT v2 더하기.

## 사용자 답 대기
- [ ] 이 기계의 `/hdd_data` 가 18:00 뒤에도 남는가(옛 체크포인트 약 2.7 TB 는 HF 에 없음).
- [ ] 다음 GPU 서비스의 카드 종류와 장수.
- [ ] AMC23 · MATH500 을 판정에 더할지, 모델 크기 · 코딩 통과선.
- [ ] (사용자) W&B 키 바꾸기, 옛 HF 토큰 지우기.
