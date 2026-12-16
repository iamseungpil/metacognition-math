# 다른 서버에서 받아 돌리기 — 경로 설정과 체크포인트 내려받기 (12-16)

## 1. 경로는 한 파일에서 정한다

`configs/paths.yaml` 에 모든 경로가 있다. 적힌 값은 원래 서버(H100 박스)의 값이다. 다른 서버에서는 이 파일을 고치지 않고, 같은 폴더에 `paths.local.yaml` 을 만들어 바꿀 줄만 적는다(깃에 올라가지 않는다).

```yaml
# configs/paths.local.yaml — 보통 이 세 줄이면 된다
root: /workspace/rlbt                     # 큰 파일을 둘 디스크
repo: /workspace/metacognition-math       # 이 저장소를 받은 자리
runcopy: ${repo}/scripts/launch           # 실행 사본: 새 서버에는 옛 실행 사본 폴더가 없으므로 저장소 안의 것을 쓴다
```

나머지(모델·데이터·체크포인트·평가·로그·파이썬 환경)는 `root` 에서 따라 나온다. 하나만 다른 자리에 두려면 그 키를 한 줄 더 적는다(예: `env_verl: /opt/envs/verl09`). 단 `models` · `data` · `ckpt` · `logs` 는 `work` 아래 고정이다.

```bash
python3 scripts/exp/paths.py
```
풀린 값 전체가 나온다. 여기서 경로가 맞는지 먼저 본다.

```bash
source scripts/exp/paths.sh
```
셸에 `RLBT_*` 변수로 내보낸다. 손으로 런처를 부를 때(평가 등)는 이것을 먼저 한다. `scripts/exp/train.sh` 로 부르는 학습은 `paths.local.yaml` 이 있으면 명령 앞에 이 줄을 스스로 넣는다.

우선순위: 환경변수 `RLBT_<키 대문자>` > `paths.local.yaml` > `paths.yaml`. 원래 서버에는 `paths.local.yaml` 이 없으므로 명령이 예전과 글자 하나까지 같다(12-16 확인: v2 · v3 행의 `--print`, v2 의 `mc/run.sh --dry-run`).

토큰(`HF_TOKEN` 등)은 저장소 맨 위 `.env` 에만 둔다. `paths.sh` 가 그 파일을 읽는다. yaml·코드·문서에는 적지 않는다.

## 2. 허깅페이스에 무엇이 있나

체크포인트 저장소 `iamseungpil/rlbt-w200-ckpt` (12-16 목록 확인):

| 저장소 안 경로 | 내용 | 용량 |
| --- | --- | --- |
| `start_models/merged_W_rlbt_s3_step20_pubfix/` | **v3 2단계의 시작 모델** (v1 스텝 20 가중치 + `rope_theta: 5000000`) | 8 GB |
| `<이름>_stepN/` (맨 위) | 평가용 합친 모델. `W_rlbt_s3_step{20,60,100,200}`, `pub_W200_{grpo,rlrt,rlsd_paper}_s3_step…`, `pub_W200_{sdpo,opsd}_s3_step20` | 각 8 GB |
| `resume/<버전>/global_step_N/` | 이어 학습용 전체 상태(모델 + 옵티마이저 + `data.pt`) | 각 약 50 GB |
| `raw_fp32/<버전>/step_NNN/` | 그 스텝의 모델만(fp32) | 각 약 18 GB |
| `resume/<버전>/lineage/` | RLBT 실행의 `FOLDER_NAME.txt` · `RUN_ENV.txt` · `FIRST_REF_PFX.json` | 작음 |
| `env/` | 파이썬 환경의 패키지 목록(`verl09`, `simplerl`) | 작음 |

버전 폴더: `RLBT_v1_cont_coef1to025`(200, 완료) · `RLBT_v2_mix_decay30_to_grpo`(30) · `GRPO`(200) · `RLSD`(200) · `RLRT`(190) · `SDPO`(180) · `OPSD`(170).

데이터 저장소 `iamseungpil/metacot-cd9-data`: `data/`(평가용 `hdev_all.parquet`, `math_val_plain.parquet` 등) · `dapo_asis_1212/q4inst_base_boxed/`(공개 설정의 학습 데이터: `rlbt_rows_keepall.parquet`, `controls_train_all.parquet`) · `eval_w200_1212/`(끝난 평가) · `logs_w200_1212/` · `code_snapshots/`.

## 3. 받기

```bash
source scripts/exp/paths.sh
```
```bash
python3 scripts/exp/hf_fetch.py --list
```
저장소에 지금 있는 것과 등록부(`paths.yaml` 의 `checkpoints`)를 보여 준다.

```bash
python3 scripts/exp/hf_fetch.py v3_start --dry
```
받을 파일과 용량만 본다. `--dry` 를 빼면 받는다.

```bash
python3 scripts/exp/hf_fetch.py v3_start
```
v3 을 시작하는 데는 이것 하나면 된다(8 GB → `models/merged_W_rlbt_s3_step20_pubfix`).

```bash
python3 scripts/exp/hf_fetch.py --src resume/RLRT/global_step_190 --dst "$RLBT_CKPT_PUB/W200_rlrt_s3/global_step_190"
```
등록부에 없는 것은 저장소 안 경로와 둘 자리를 직접 준다.

```bash
python3 scripts/exp/hf_fetch.py --data
```
`data/` 의 parquet 을 `paths.data` 로 받는다.

받는 방식: 같은 디스크의 임시 자리(`.hf_stage`)에 받은 뒤 옮긴다. 끊기면 다시 실행하면 이어 받는다. 끝나면 모든 파일의 크기를 저장소와 대조하고, 다르면 실패로 끝난다. 이름에 `pubfix` 가 든 모델은 `config.json` 에 `rope_theta: 5000000` 이 있는지도 본다(없으면 공개 코드가 위치 인코딩을 잘못 읽어 스텝 1 정답률이 무너진다). `global_step_N` 을 받으면 옆에 `latest_checkpointed_iteration.txt` 를 N 으로 쓴다.

등록부에 새 줄을 더하는 법(`paths.yaml` 또는 `paths.local.yaml` 의 `checkpoints:` 아래):
```yaml
  rlrt_resume: resume/RLRT/global_step_190 -> ${ckpt_pub}/W200_rlrt_s3/global_step_190
```

허깅페이스에 없는 것: 기준 모델 `Qwen3-4B-Instruct-2507`(공식 저장소 `Qwen/Qwen3-4B-Instruct-2507` 에서 `models/` 로 받는다), 공개 RLRT 코드(`ext/self-distillation-analysis`), 파이썬 환경(`env/` 의 패키지 목록으로 다시 만든다), 옛 체크포인트 약 2.7 TB.

## 4. 이어 학습할 때 주의

- **대조군(공개 코드)**: 상태를 `checkpoints/pub/W200_<arm>_s3/global_step_N` 에 두고 `bash scripts/exp/train.sh rl_W_<arm>_s3_L200 --submit`. 이어 받기는 자동이다.
- **RLBT v2**: 폴더 이름이 실행 이름과 같아야 한다. 등록부의 `v2_resume` 이 그 이름으로 받는다(`lineage/FOLDER_NAME.txt` 와 같다; `train.sh rl_Wmix_rlbt_s3_L200 --dry` 의 `LB=` 와 대조한다). `v2_lineage` 로 받은 `RUN_ENV.txt` · `FIRST_REF_PFX.json` 을 그 폴더에 넣는다.
- **`RUN_ENV.txt` 안의 데이터 경로**: 이 파일에 `DATA_TRAIN=/hdd_data/seungpil/scratch/data/…` 가 원래 서버의 절대 경로로 적혀 있고, `mc/run.sh` 는 지금 설정과 한 글자라도 다르면 이어 학습을 거부한다. 새 서버에서는 같은 파일임을 확인한 뒤(크기·sha256) `RUN_ENV.txt` 의 그 경로만 새 자리로 고친다. 다른 항목은 고치지 않는다.
- **v3**: 새로 시작하는 실행이라 이어 받을 상태가 없다. 시작 모델만 있으면 된다.

## 5. 새 서버에서 처음 한 번 — 순서

1. 저장소를 받고 `configs/paths.local.yaml` 을 쓴다. `python3 scripts/exp/paths.py` 로 확인.
2. `.env` 에 `HF_TOKEN` 을 넣는다(저장소가 비공개일 때).
3. 파이썬 환경 두 개를 만든다: `env_verl`(RLBT 학습·평가), `env_pub`(공개 코드). 패키지 목록은 HF `env/`.
4. 기준 모델, 공개 RLRT 코드, `hf_fetch.py --data`, `hf_fetch.py v3_start`.
5. `bash scripts/exp/train.sh rl_W2s_rlbt20grpo_s3_L180 --print` 로 명령의 경로가 새 서버 것인지 본다.
6. GPU 없이 `CUDA_VISIBLE_DEVICES="" python3 -m pytest -q tests/mc`.
7. 짧은 시험 실행(`SMOKE=1`) 뒤 본 실행.
