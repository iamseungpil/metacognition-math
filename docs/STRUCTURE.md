# 저장소 구조 — 무엇이 현행이고 무엇이 옛 것인가 (12-16)

처음 온 사람은 이 순서로 읽는다: `docs/INTENT.md`(계획과 지금 상태) → `tasks/todo.md`(할 일) → 이 문서(어디에 무엇이 있나) → `docs/CHECKPOINTS.md`(다른 서버에서 받아 돌리기).

## 1. 현행 — 지금 실험이 쓰는 것

```
metacognition-math/
├── configs/
│   ├── paths.yaml              ★ 경로·체크포인트 한곳 관리 (서버마다 paths.local.yaml 로 덮어씀)
│   └── countdown_6arm.yaml       mc/run.sh 가 읽는 트레이너 설정 (이름만 옛 것, 현행)
├── mc/                         ★ RLBT 학습 코드 (우리 코드; tests/mc 와 합쳐 5,000줄 이하)
│   ├── run.sh                    학습 실행 한 줄 진입점 (환경변수 손잡이 → 실행 이름 → 트레이너)
│   ├── trainer.py                veRL 트레이너에 얹은 부분 (앞부분 붙이기, 스텝 기록)
│   ├── train_hook.py             보상·크레딧·교사 문맥 (RLBT 의 핵심)
│   ├── ref_worker.py             눈 가린 교사의 손실 (상위 K KL)
│   ├── grade.py                  채점 (박스 찾기, 수학 동치, 생각 모드 구역 나누기)
│   ├── pool.py · probe.py        첫 시도 모으기 · 이어쓰기 탐침
│   ├── context.py · rollout.py   프롬프트·생각 모드 스위치 · 표집
│   ├── eval.py · shift_check.py · credit.py
│   └── README.md                 손잡이 목록과 지운 손잡이
├── tests/mc/                   ★ mc/ 의 테스트 (CPU: python3 -m pytest -q tests/mc)
├── scripts/
│   ├── exp/                    ★ 실험 진입점 — 여기만 보면 된다
│   │   ├── experiments.tsv       실험 한 줄 = 학습 한 번 (가설·기준 행·통과선·상태)
│   │   ├── train.sh · exp.py     표의 행 → 명령 (--print / --dry / --submit)
│   │   ├── rlbt.sh               RLBT 런처 (v1 · v2)
│   │   ├── control.sh            대조군(GRPO·RLSD·RLRT·SDPO·OPSD)과 RLBT v3 · control_reward.py = 채점기
│   │   ├── eval.sh               평가 · eval_generate.py = 답 만들기와 채점
│   │   ├── place.sh              받은 체크포인트·데이터를 실행 자리에 연결
│   │   ├── paths.py · paths.sh   paths.yaml 읽기 (파이썬 / 셸)
│   │   ├── hf_fetch.py           허깅페이스에서 체크포인트·데이터 받기
│   │   ├── hf_sync.py            허깅페이스로 올리기 (백업)
│   │   ├── eqstep.py · curve.py · an_*.py   표·곡선·분석 (an_think_format.py = 생각 모드 사전 확인)
│   │   └── README.md
│   ├── data/                   ★ 학습 데이터 만들기: problem_list → pool → first_attempts → rlbt_rows · control_rows · opsd_refs
│   ├── slurm/                  ★ 한강 서버 실행: node.sh (노드 하나에 실험 네 개까지), setup.sh (처음 한 번)
│   ├── local/                    GPU 큐 (gpu_queue.py, env.sh) — 현행은 이 둘
│   └── patch_math_verify.py      채점 라이브러리 패치 (환경 만들 때 한 번)
├── paper_rlbt/                 ★ 논문 분석 코드 (논문 절마다 폴더 하나; README.md 에 표·그림별 명령)
├── env/                          환경 잠금 파일 · 공개 코드 수정분(patches/) · 설치 스크립트
├── docs/
│   ├── INTENT.md · LEARNING.md   계획 · 배운 것
│   ├── RESULTS_cd9.md            숫자 원장
│   ├── TRIED_AXES_1205.md        이미 해 본 축 (새 실험 전에 찾아본다)
│   ├── STRUCTURE.md · CHECKPOINTS.md   이 문서 · 체크포인트 받기
│   └── paper_notes/ · figs/ · site/
├── tasks/todo.md · lessons.md    할 일 · 실수에서 배운 규칙
├── paper/                        논문 원고
└── CLAUDE.md                     작업 규칙 (맨 위 «현행 상태» 절만 현행)
```

저장소 밖에 있는 것(큰 파일; 자리는 `configs/paths.yaml`): 모델 `models/`, 학습 데이터 `data/`, 체크포인트 `checkpoints/`, 평가 결과 `eval/`, 로그 `logs/`, 공개 RLRT 코드 `ext/self-distillation-analysis`, 파이썬 환경 `envs/`.

## 2. 옛 것 — 현행 실험은 읽지 않는다

| 자리 | 파일 수 | 무엇 | 현행이 쓰는가 |
| --- | --- | --- | --- |
| `archive/` | 552 | 닫힌 세대의 런처·문서·결과 | 아니오 |
| `src/` | 109 | 옛 트레이너(verl_sdc.py 등, 메타 토큰 세대) | 아니오 |
| `scripts/` 맨 위와 `remote/`, `code/` | 약 150 | 옛 세대의 데이터 만들기·분석·런처 | `patch_math_verify.py` 하나만 |
| `archive/launch_closed_1217/` (옛 `scripts/launch/`) | 207 | 닫힌 실험의 실행 사본 (a###_ 번호순) | 아니오 (기록) |
| `scripts/local/` 의 나머지 | 73 | 옛 팔 런처·감시 스크립트 | 아니오 |
| `tests/` (tests/mc 제외) | 130 | 옛 트레이너의 테스트 | 아니오 |
| `configs/` 의 나머지 | 103 | 옛 SFT·RL 설정 | 아니오 |
| `results/` · `experiments/` · `probes/` · `legacy/` · `share/` · `logs/` | 약 260 | 옛 결과·탐침 | 아니오 |
| 맨 위의 `h100std_*.yaml` 6개 · `countdown_rl_6arm.yaml` · `build_b0_gold.py` · `ARCHITECTURE.md` · `NODE_POLICY.md` | 10 | amlt 클러스터 세대 | 아니오 |
| `CLAUDE.md` 의 «Compute» 이하 | — | amlt·SFT 세대 설명 | 아니오 (맨 위 절이 우선) |

옛 것을 `archive/` 로 옮기는 계획은 `mc/ARCHIVE_PLAN.md` 에 있고 **아직 실행하지 않았다**. 옮기면 찾기는 쉬워지지만 원래 서버가 같은 브랜치에 매시간 올리고 실행 사본이 `scripts/launch` 를 가리키므로, 원래 서버의 작업이 멈춘 것을 확인한 뒤 한 번에 한다.

## 3. mc/ 안의 닫힌 스위치

- 12-16 에 지운 것: `PFX_RLSD` · `PFX_RLSD_EPS`(RLBT 의 RLSD 판, 표의 네 행이 12-12 에 닫힘) — 115줄. 지운 손잡이를 주면 실행이 바로 멈춘다(`train_hook.DELETED_KNOBS`).
- 남은 것: `tasks/todo.md` 4절의 «닫힌 스위치 약 450 ~ 550줄». 지울 때마다 같은 명령의 `--dry` 출력과 스텝 1 지표가 같은지 본다(GPU 필요).
- 부르는 곳이 없는 함수는 12-16 점검에서 없었다.
