#!/usr/bin/env bash
# mc/run.sh ARM SEED [STEPS=50] [--dry-run] — one training run of `mc.trainer` (ARM = SPONT_PFX, the only arm), then merge + eval.
# Normally called by a launcher (scripts/exp/rlbt.sh); experiments are rows of scripts/exp/experiments.tsv.
# SPONT_PFX = K continuations after a fixed first attempt (DATA_TRAIN prompt column, PROMPT_VARIANT=plain), verl GRPO, LABEL=gold,
#   agent loop mc_prefix (mc/agent_loop.yaml), RESP_LEN 4096, ROLLOUT_N 8, MAX_PROMPT 8704 (longer prompts are dropped by verl:
#   mc/trainer.check_prompt_lengths refuses them first), LR 1e-6 constant (no warmup, so a longer STEPS resumes the same schedule).
# Trainer env (read by mc/train_hook.py, mc/ref_worker.py, mc/trainer.py; see their docstrings):
#   PFX_TRUNC=keep|mask|zero|newbox (+PFX_TRUNC_R) · PFX_BREAK_W · PFX_REP · PFX_WEIGHT_KEY · PFX_DATA_SKIP · PFX_GUARD_ABS · PFX_MIX=1 · PFX_CAP
#   teacher: PFX_DISTILL>0 + PFX_OPSD_K=k (+PFX_OPSD_COEF, PFX_OPSD_DECAY, PFX_TEACHER_CTX=blind|same|other|doubt|route, PFX_BLIND_NOTE, PFX_RLSD=1|kl (kl = KL + adv weight) [+PFX_RLSD_EPS], PFX_OPSD_GATE=outcome) · MC_TEACHER_PATH=<merged HF dir> (frozen ref/teacher weights only; lineage _tw<md5[:6]>)
#   MC_THINK · MC_LEAN_LOGITS · MC_ENT_CHUNK · KL_COEF · CLIP_HIGH · MINI_BATCH · LR · TRAIN_BATCH · MODEL_PATH · DATA_TRAIN · CONFIG_NAME · TAG
#   Deleted knobs (mc/train_hook.DELETED_KNOBS) stop the run.
# Lineage = checkpoint dir name; it carries every knob above that changes training, so a different run never resumes another's
#   checkpoint (resume_mode=auto). RUN_ENV.txt guards the knobs that are not in the name.
# TRAIN_DONE = `steps=<reached> <time>`: if >= STEPS only merge + eval run. EVAL_STEPS: unset = every global_step, `10,25` = those, `0` = none.
# No wandb, no git, no 8-bit optimizer (bitsandbytes missing in verl09: torch AdamW + optimizer_offload). The queue sets CUDA_VISIBLE_DEVICES.
set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
DRY_RUN=0
POSITIONAL=()
for a in "$@"; do
  case "$a" in
    --dry-run) DRY_RUN=1 ;;
    *) POSITIONAL+=("$a") ;;
  esac
done
set -- "${POSITIONAL[@]:-}"

ARM="${1:?ARM required (SPONT_PFX)}"
SEED="${2:?SEED required}"
STEPS="${3:-50}"

# shellcheck disable=SC1091
source "${_SCRIPT_DIR}/../scripts/local/env.sh"
cd "${REPO_ROOT}"
if [ -n "${VERL_ENV:-}" ]; then
  [ -x "${VERL_ENV}/bin/python" ] || { echo "[mc] FATAL: VERL_ENV has no bin/python" >&2; exit 1; }
  export PATH="${VERL_ENV}/bin:${PATH}"; export VIRTUAL_ENV="${VERL_ENV}"
fi

case "${ARM}" in
  SPONT_PFX) ;;
  *) echo "[mc] FATAL: ARM=${ARM} 은 SPONT_PFX 여야 한다(다른 팔은 0925 에 폐기)" >&2; exit 1 ;;
esac
: "${PROMPT_VARIANT:=plain}" "${LR_SCHED:=constant}" "${LABEL:=gold}"
: "${RESP_LEN:=4096}" "${ROLLOUT_N:=8}" "${MAX_PROMPT:=8704}"
: "${DATA_TRAIN:=${WORK}/data/mc_pfx_200_plain.parquet}"
: "${DATA_VAL:=${WORK}/data/math_val_plain.parquet}"
PFX_ARGS=("actor_rollout_ref.rollout.agent.agent_loop_config_path=${_SCRIPT_DIR}/agent_loop.yaml"
          "actor_rollout_ref.rollout.agent.default_agent_loop=mc_prefix")

export OUTCOME_MODE="${OUTCOME_MODE:-group}"
[ "${OUTCOME_MODE}" = "group" ] || { echo "[mc] FATAL: SPONT_PFX 는 OUTCOME_MODE=group 전용이다" >&2; exit 1; }
for k in PFX_DISTILL_START PFX_DISTILL_NOTE PFX_DISTILL_CLEAN PFX_ADV_CAP PFX_TEACH_POOL PFX_TEACH_BRIDGE PFX_TEACHER; do [ -z "${!k:-}" ] || { echo "[mc] FATAL: ${k} 는 지운 손잡이(수정 94: 막힌 자리 창 C/Cs 닫힘 · ADV_CAP = CH 종결 · TEACH_POOL·BRIDGE = 수정 94–97 삭제)" >&2; exit 1; }; done
case "${LR_SCHED}" in cosine|constant) ;; *) echo "[mc] FATAL: LR_SCHED=${LR_SCHED} 은 cosine|constant" >&2; exit 1 ;; esac
case "${MC_THINK:-0}" in 0|1) ;; *) echo "[mc] FATAL: MC_THINK=${MC_THINK} 은 0|1(11-06 생각 모드)" >&2; exit 1 ;; esac

MODEL_PATH="${MODEL_PATH:-${ROOT}/scratch/models/Qwen3-4B-Instruct-2507}"
# ★계보 = ckpt 디렉터리. 프롬프트·체크비용·포크·LR 일정이 다른 런이 같은 디렉터리를 쓰면
#   `resume_mode=auto` 가 **남의 체크포인트**에서 이어 버린다(0921 발견) — 다른 것은 전부 박는다.
export PROMPT_VARIANT
V4=""                                    # PFX-B 기본은 옛 이름 그대로(계보에 아무것도 안 박는다)
[ "${PFX_TRUNC:-keep}" = "mask" ] && V4="${V4}_tm"                  # 수정 32: 잘린 이어쓰기 = 학습에서 제외
[ "${PFX_TRUNC:-keep}" = "zero" ] && V4="${V4}_t0${PFX_TRUNC_R:+_tr${PFX_TRUNC_R}}"                  # 10-22: 잘린 답 = 보상 0(표준 verl·RLRT GRPO 대조)
[ "${PFX_TRUNC:-keep}" = "newbox" ] && V4="${V4}_tnb${PFX_TRUNC_R:+_tr${PFX_TRUNC_R}}"   # 12-10: as zero, but a cut row with its own new box is graded
[ -n "${PFX_BREAK_W:-}" ] && V4="${V4}_bw${PFX_BREAK_W}"             # 수정 43: 뒤집은 실패 벌 × w
[ -n "${PFX_REP:-}" ] && V4="${V4}_rp${PFX_REP}"                   # 수정 43: 반복 확인 벌
[ -n "${PFX_DISTILL:-}" ] && V4="${V4}_ds${PFX_DISTILL}$([ -n "${PFX_OPSD_K:-}" ] && echo "K${PFX_OPSD_K}${PFX_OPSD_COEF:+l${PFX_OPSD_COEF}}${PFX_OPSD_DECAY:+dc${PFX_OPSD_DECAY}}$([ "${PFX_MIX:-}" = 1 ] && echo mix || true)" || true)"   # teacher on · K<k>[l<λ>][dc<d>][mix] = top-k KL, coef, decay, row mix
[ -n "${PFX_CAP:-}" ] && V4="${V4}_pc${PFX_CAP}"                   # 12-06: prefix rows stop at PFX_CAP tokens (RESP_LEN = plain-row width)
[ -n "${PFX_TEACHER_CTX:-}" ] && V4="${V4}_tc${PFX_TEACHER_CTX}"   # 수정 98: OPSD 선생님 문맥 모드(doubt|blind|route)
[ -n "${KL_COEF:-}" ] && V4="${V4}_kl${KL_COEF}"                   # 수정 53: 전역 KL 손실 계수(기본 yaml .002)
[ -n "${PFX_RLSD:-}" ] && V4="${V4}_rlsd$([ "${PFX_RLSD}" = kl ] && echo kl || true)${PFX_RLSD_EPS:+e${PFX_RLSD_EPS}}"; [ -z "${PFX_OPSD_GATE:-}" ] || V4="${V4}_gto"   # 12-08 _gto = PFX_OPSD_GATE=outcome · a223 (12-06 port): teacher = per-token weight of the outcome adv (no KL) · e<ε>
[ -n "${CLIP_HIGH:-}" ] && V4="${V4}_chi${CLIP_HIGH}"             # 수정 70: DAPO clip-higher(낮은 쪽 .2 고정)
[ -n "${MINI_BATCH:-}" ] && V4="${V4}_mb${MINI_BATCH}"            # 수정 70: PPO 미니배치(기본 yaml 16)
[ "${ROLLOUT_N}" = "8" ] || V4="${V4}_n${ROLLOUT_N}"               # 11-06 절제: 묶음 크기(기본 8 은 옛 이름 그대로)
[ "${LR:-1e-6}" = "1e-6" ] || V4="${V4}_lr${LR}"                   # 11-06 절제: 학습률(기본 1e-6 은 옛 이름 그대로)
[ "${MC_THINK:-0}" = "1" ] && V4="${V4}_think"                     # 11-06 생각 모드(Qwen3 혼합 모델; 기본 끔은 옛 이름 그대로)
[ -z "${MC_TEACHER_PATH:-}" ] || V4="${V4}_tw$(printf %s "${MC_TEACHER_PATH}" | md5sum | cut -c1-6)"   # 12-03 (back 12-08): 얼린 선생님(ref) 무게만 다른 경로(비면 옛 이름 그대로)
[ -z "${MC_SCORER:-}" ] || V4="${V4}_${MC_SCORER##*:}"   # 12-10 code track: MC_SCORER=module:obj replaces the math grader (mc/train_hook.pfx_rewards); unset = old name
[ "${PROMPT_VARIANT}" = "plain" ] || V4="${V4}_${PROMPT_VARIANT}"
[ "${LR_SCHED}" = "constant" ] || V4="${V4}_${LR_SCHED}"
LINEAGE="mc_${ARM}_${LABEL:-gold}_s${SEED}_r${RESP_LEN}${V4}"
# TAG: 같은 ARM·LABEL·SEED 의 변형(예: 다른 풀·스모크)을 계보에서 가른다.
[ -n "${TAG:-}" ] && LINEAGE="${LINEAGE}_${TAG}"
# CKPT_DIR 는 덮어쓸 수 있다(테스트가 마커 로직을 임시 디렉터리에서 검증한다).
CKPT_DIR="${CKPT_DIR:-${WORK}/checkpoints/${LINEAGE}}"
LOG_FILE="${WORK}/logs/${LINEAGE}.log"

export LABEL="${LABEL:-gold}"
export MC_CKPT_DIR="${CKPT_DIR}"

# ★MAX_PROMPT(기본 8704, 위) 보다 긴 프롬프트는 verl 이 **조용히 버린다** — 트레이너가 발사 전에 전 행을 검사한다.
MAX_RESP="${RESP_LEN}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-$((MAX_PROMPT + MAX_RESP + 256))}"

export RAY_TMPDIR="${ROOT}/r/$(printf '%s' "${LINEAGE}" | md5sum | cut -c1-8)"
mkdir -p "${RAY_TMPDIR}" "${CKPT_DIR}" "${WORK}/logs"
# 루트 디스크 보호(0922): 임시·컴파일 캐시를 전부 HDD 로 돌린다.
export TMPDIR="${ROOT}/tmp"
export TORCHINDUCTOR_CACHE_DIR="${ROOT}/cache/torchinductor"
export TRITON_CACHE_DIR="${ROOT}/cache/triton"
export VLLM_CACHE_ROOT="${ROOT}/cache/vllm"
mkdir -p "${TMPDIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}" "${VLLM_CACHE_ROOT}"
unset RAY_ADDRESS || true
export WANDB_MODE=disabled      # wandb 금지(운용 규칙)
# ★2026-09-21 사고: Ray 가 num_cpus(124)만큼 워커를 **선기동**해 NFS import 타임아웃으로 죽고
#   main_task 가 영원히 대기했다. raylet env 로만 먹으므로 ray.init 전에(= 여기서) 심는다.
export RAY_enable_worker_prestart=0
export RAY_prestart_worker_first_driver=0

# constant 는 verl 0.9 FSDPOptimizerConfig 의 warmup_style(→lr_scheduler_type) + 워밍업 비율 0.
LR_ARGS=()
if [ "${LR_SCHED}" = "constant" ]; then
  LR_ARGS=("actor_rollout_ref.actor.optim.warmup_style=constant"
           "actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0" ${LR_WARMUP:+"actor_rollout_ref.actor.optim.lr_warmup_steps=${LR_WARMUP}"})   # LR_WARMUP=10 = public RLRT ramp (12-12)
fi
TRAIN_CMD=(python -u -m mc.trainer
  "--config-name=${CONFIG_NAME:-countdown_6arm}"
  "++mode=MATH_META"
  "++algorithm.math_arm=${ARM}"
  "trainer.experiment_name=${LINEAGE}"
  "trainer.default_local_dir=${CKPT_DIR}"
  "trainer.project_name=metacot-math-local"
  "trainer.nnodes=1"
  "trainer.n_gpus_per_node=${N_GPUS:-1}"   # 원격 4×A100: N_GPUS=4 (기본 1 = 이 박스)
  "actor_rollout_ref.model.path=${MODEL_PATH}"
  "actor_rollout_ref.rollout.tensor_model_parallel_size=1"
  "actor_rollout_ref.rollout.n=${ROLLOUT_N}"
  "actor_rollout_ref.rollout.temperature=1.0"
  "actor_rollout_ref.rollout.top_k=-1"
  "actor_rollout_ref.rollout.top_p=1.0"
  "actor_rollout_ref.actor.optim.lr=${LR:-1e-6}"
  ${LR_ARGS[@]+"${LR_ARGS[@]}"}
  ${PFX_ARGS[@]+"${PFX_ARGS[@]}"}
  "data.train_files=${DATA_TRAIN}"
  "data.val_files=${DATA_VAL}"
  "++data.seed=${SEED}"
  ${DATA_SHUFFLE:+"++data.shuffle=${DATA_SHUFFLE}"}   # [A151] False = 사전 섞은 parquet 을 순서대로 한 번(verl SequentialSampler)
  "++data.apply_chat_template_kwargs.enable_thinking=$([ "${MC_THINK:-0}" = 1 ] || [ "${PROMPT_VARIANT}" = base_boxed ] && echo true || echo false)"
  "data.train_batch_size=${TRAIN_BATCH:-32}"
  "data.max_prompt_length=${MAX_PROMPT}"
  "data.max_response_length=${MAX_RESP}"
  "actor_rollout_ref.rollout.max_model_len=${MAX_MODEL_LEN}"
  "actor_rollout_ref.rollout.max_num_batched_tokens=${MAX_MODEL_LEN}"
  "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1"
  "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1"
  "actor_rollout_ref.rollout.gpu_memory_utilization=${VLLM_UTIL:-0.35}"
  # ★torch AdamW 고정 — verl09 env 에 bitsandbytes 가 없다(위 머리말).
  "actor_rollout_ref.actor.optim.optimizer_impl=torch.optim"
  "actor_rollout_ref.actor.optim.optimizer=AdamW"
  ${MC_ENT_CHUNK:+"actor_rollout_ref.actor.entropy_from_logits_with_chunking=True"}   # memory only (long continuations); same numbers
  ${MC_ENT_CHUNK:+"actor_rollout_ref.actor.entropy_checkpointing=True"}
  "actor_rollout_ref.ref.fsdp_config.param_offload=$([ "${REF_OFFLOAD:-0}" = "1" ] && echo true || echo false)"
  # ★8비트 옵티마이저를 못 쓰므로 메모리는 이 오프로드가 맡는다 — 끄는 손잡이를 두지 않는다.
  "actor_rollout_ref.actor.fsdp_config.optimizer_offload=true"
  "actor_rollout_ref.actor.fsdp_config.param_offload=$([ "${ACTOR_OFFLOAD:-0}" = "1" ] && echo true || echo false)"
  # 엔트로피 항이 10k토큰 × 152k 어휘 로짓 사본을 남겨 1행 backward +17GB — 끈다(수정 10).
  "actor_rollout_ref.actor.entropy_coeff=0"
  ${KL_COEF:+"actor_rollout_ref.actor.kl_loss_coef=${KL_COEF}"}
  ${CLIP_HIGH:+"++actor_rollout_ref.actor.clip_ratio_low=0.2"} ${CLIP_HIGH:+"++actor_rollout_ref.actor.clip_ratio_high=${CLIP_HIGH}"}
  ${MINI_BATCH:+"actor_rollout_ref.actor.ppo_mini_batch_size=${MINI_BATCH}"}
  "++actor_rollout_ref.model.enable_activation_offload=true"
  "actor_rollout_ref.rollout.enforce_eager=true"
  "++trainer.total_training_steps=${STEPS}"
  "trainer.resume_mode=auto"
  ${CKPT_LOAD:+"actor_rollout_ref.actor.checkpoint.load_contents=${CKPT_LOAD}"}   # launcher only: first resume from a kept model ([model] = no optimizer/extra)
  "trainer.save_freq=${SAVE_FREQ:-5}"
  "trainer.max_actor_ckpt_to_keep=${CKPT_KEEP:-2}"   # 10-21: 촘촘한 저장(양보 대비) · 최근 2개만 남김(디스크)
  "trainer.test_freq=0"
  "++trainer.val_before_train=False"
  "++hydra.searchpath=[pkg://verl/trainer/config]"
)

echo "[mc] LINEAGE=${LINEAGE} ARM=${ARM} SEED=${SEED} STEPS=${STEPS} LABEL=${LABEL} RESP_LEN=${RESP_LEN} ROLLOUT_N=${ROLLOUT_N} PROMPT_VARIANT=${PROMPT_VARIANT} OUTCOME_MODE=${OUTCOME_MODE} LR_SCHED=${LR_SCHED} LR=${LR:-1e-6} TRAIN_BATCH=${TRAIN_BATCH:-32} PFX_FORK=${PFX_FORK:-} PFX_BREAK_W=${PFX_BREAK_W:-} PFX_REP=${PFX_REP:-} PFX_TRUNC=${PFX_TRUNC:-keep} EVAL_STEPS=${EVAL_STEPS:-all} MODEL_PATH=${MODEL_PATH}"
echo "[mc] ckpt=${CKPT_DIR} log=${LOG_FILE} data=${DATA_TRAIN}"
echo "[mc] exact train command:"; printf '  %q' "${TRAIN_CMD[@]}"; echo
# ★이어 학습 안전(0926): 계보 이름에 없는 손잡이(LR·데이터·표집 무게 …)가 바뀐 채 같은 체크포인트를 잇지 못하게 한다.
RUN_ENV="LR=${LR:-1e-6} DATA_TRAIN=${DATA_TRAIN} PFX_WEIGHT_KEY=${PFX_WEIGHT_KEY:-weight} TRAIN_BATCH=${TRAIN_BATCH:-32} ROLLOUT_N=${ROLLOUT_N} RESP_LEN=${RESP_LEN} MAX_PROMPT=${MAX_PROMPT} LR_SCHED=${LR_SCHED} PROMPT_VARIANT=${PROMPT_VARIANT} LABEL=${LABEL:-gold} PFX_FORK=${PFX_FORK:-} PFX_CHECK_COST= PFX_CHECK_W="   # 빈 두 칸 = 옛 RUN_ENV.txt 와 같은 문자열(R2 삭제)
[ "${PFX_TRUNC:-keep}" = "keep" ] || RUN_ENV="${RUN_ENV} PFX_TRUNC=${PFX_TRUNC}"          # 기본값이면 옛 기록과 같은 문자열
[ -z "${PFX_BREAK_W:-}" ] || RUN_ENV="${RUN_ENV} PFX_BREAK_W=${PFX_BREAK_W}"
[ -z "${PFX_REP:-}" ] || RUN_ENV="${RUN_ENV} PFX_REP=${PFX_REP}"
[ -z "${PFX_DISTILL:-}" ] || RUN_ENV="${RUN_ENV} PFX_DISTILL=${PFX_DISTILL}"
[ -z "${PFX_OPSD_K:-}" ] || RUN_ENV="${RUN_ENV} PFX_OPSD_K=${PFX_OPSD_K}"                         # 수정 93
[ -z "${PFX_OPSD_COEF:-}" ] || RUN_ENV="${RUN_ENV} PFX_OPSD_COEF=${PFX_OPSD_COEF}"; [ -z "${PFX_OPSD_DECAY:-}" ] || RUN_ENV="${RUN_ENV} PFX_OPSD_DECAY=${PFX_OPSD_DECAY}"; [ -z "${LR_WARMUP:-}" ] || RUN_ENV="${RUN_ENV} LR_WARMUP=${LR_WARMUP}"
[ "${PFX_MIX:-}" != 1 ] || RUN_ENV="${RUN_ENV} PFX_MIX=1"; [ -z "${PFX_CAP:-}" ] || RUN_ENV="${RUN_ENV} PFX_CAP=${PFX_CAP}"   # 12-06 row mix · prefix-row cap
[ -z "${PFX_TEACHER_CTX:-}" ] || RUN_ENV="${RUN_ENV} PFX_TEACHER_CTX=${PFX_TEACHER_CTX}"
[ -z "${PFX_RLSD:-}" ] || RUN_ENV="${RUN_ENV} PFX_RLSD=${PFX_RLSD}"; [ -z "${PFX_RLSD_EPS:-}" ] || RUN_ENV="${RUN_ENV} PFX_RLSD_EPS=${PFX_RLSD_EPS}"; [ -z "${PFX_OPSD_GATE:-}" ] || RUN_ENV="${RUN_ENV} PFX_OPSD_GATE=${PFX_OPSD_GATE}"   # a223 · 12-08
[ -z "${KL_COEF:-}" ] || RUN_ENV="${RUN_ENV} KL_COEF=${KL_COEF}"
[ -z "${CLIP_HIGH:-}" ] || RUN_ENV="${RUN_ENV} CLIP_HIGH=${CLIP_HIGH}"
[ -z "${MINI_BATCH:-}" ] || RUN_ENV="${RUN_ENV} MINI_BATCH=${MINI_BATCH}"
[ -z "${PFX_GUARD_ABS:-}" ] || RUN_ENV="${RUN_ENV} PFX_GUARD_ABS=${PFX_GUARD_ABS}"
[ -z "${N_GPUS:-}" ] || RUN_ENV="${RUN_ENV} N_GPUS=${N_GPUS}"
[ -z "${DATA_SHUFFLE:-}" ] || RUN_ENV="${RUN_ENV} DATA_SHUFFLE=${DATA_SHUFFLE}"
[ "${MC_THINK:-0}" = "0" ] || RUN_ENV="${RUN_ENV} MC_THINK=${MC_THINK}"
[ -z "${MC_TEACHER_PATH:-}" ] || RUN_ENV="${RUN_ENV} MC_TEACHER_PATH=${MC_TEACHER_PATH}"; [ -z "${MC_SCORER:-}" ] || RUN_ENV="${RUN_ENV} MC_SCORER=${MC_SCORER}"
if [ -f "${CKPT_DIR}/RUN_ENV.txt" ] && [ "$(cat "${CKPT_DIR}/RUN_ENV.txt")" != "${RUN_ENV}" ]; then
  echo "[mc] FATAL: ${CKPT_DIR}/RUN_ENV.txt 와 설정이 다르다 — 이어 학습 금지" >&2
  diff <(tr ' ' '\n' < "${CKPT_DIR}/RUN_ENV.txt") <(tr ' ' '\n' <<< "${RUN_ENV}") >&2
  exit 1
fi
[ "${DRY_RUN}" = "1" ] || echo "${RUN_ENV}" > "${CKPT_DIR}/RUN_ENV.txt"
# ── 학습 ─────────────────────────────────────────────────────────────────────
# ★운용 사고(옛 런처): 학습은 끝났는데 병합·평가가 rc≠0 이면 재시도 래퍼가 **학습을 처음부터
#   다시** 띄웠다. 그래서 도달 스텝을 마커로 못 박고, 재시도는 병합·평가만 한다.
TRAIN_DONE="${CKPT_DIR}/TRAIN_DONE"
DONE_STEPS=""
if [ -f "${TRAIN_DONE}" ]; then
  DONE_STEPS="$(sed -n 's/^steps=\([0-9][0-9]*\).*/\1/p' "${TRAIN_DONE}" | head -1)"
fi
if [ -f "${TRAIN_DONE}" ] && { [ -z "${DONE_STEPS}" ] || [ "${DONE_STEPS}" -ge "${STEPS}" ]; }; then
  echo "[mc] TRAIN_DONE 있음($(cat "${TRAIN_DONE}")) — 학습을 건너뛰고 병합·평가만 한다"
elif [ "${DRY_RUN}" = "1" ]; then
  echo "[mc] --dry-run: 학습을 돌리지 않는다(마커 steps=${DONE_STEPS:-없음} < STEPS=${STEPS} → 실제 실행 시 최신 global_step 에서 이어 학습)"
else
  # ★rc 75 = 중단 규칙(ABORTED.txt) — 큐가 재시도하지 않는다.
  set +e
  "${TRAIN_CMD[@]}" 2>&1 | tee -a "${LOG_FILE}"
  rc="${PIPESTATUS[0]}"
  set -e
  echo "[mc] train rc=${rc}"
  if [ "${rc}" != "0" ]; then exit "${rc}"; fi
  REACHED="$(cat "${CKPT_DIR}/latest_checkpointed_iteration.txt" 2>/dev/null || echo "${STEPS}")"
  echo "steps=${REACHED} $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${TRAIN_DONE}"
  echo "[mc] TRAIN_DONE 기록: ${TRAIN_DONE} (steps=${REACHED})"
fi

# ── 병합 + 12k 등예산 평가 ───────────────────────────────────────────────────
# 실패는 **학습 rc 와 분리**한다: rc 3 으로 끝내고, 재시도해도 위 마커 때문에 학습은 다시 돌지 않는다.
EVAL_DATA="${EVAL_DATA:-${WORK}/data/math_eval_L5_800.parquet}"
EVAL_K="${EVAL_K:-8}"
EVAL_SEED="${EVAL_SEED:-11}"
POST_RC=0
post_train() {
  local step actor merged
  for step in $(ls -1 "${CKPT_DIR}" 2>/dev/null | sed -n 's/^global_step_\([0-9]*\)$/\1/p' | sort -n); do
    actor="${CKPT_DIR}/global_step_${step}/actor"
    [ -d "${actor}" ] || continue
    # EVAL_STEPS=10,25 처럼 주면 그 스텝만(12k 평가 1개 ≈ 2~3 GPU시간). `0` 이면 아무 스텝도 안 한다.
    if [ -n "${EVAL_STEPS:-}" ] && ! echo ",${EVAL_STEPS}," | grep -q ",${step},"; then continue; fi
    # 병합은 mc/probe.merged_model 한 곳 — ${WORK}/models/merged_<계보>_step<N>, 있으면 재사용.
    if ! merged="$(python -m mc.probe --merge_only "${actor}" 2>> "${LOG_FILE}")"; then
      echo "[mc] step ${step}: merge FAILED" >&2; POST_RC=3; continue
    fi
    if ! python -m mc.eval --protocol single --model_path "${merged}" \
        --dataset "parquet:${EVAL_DATA}" --k "${EVAL_K}" --seed "${EVAL_SEED}" \
        --out_dir "${WORK}/eval/${LINEAGE}_step${step}_single" \
        >> "${LOG_FILE}" 2>&1; then
      echo "[mc] step ${step} single: eval FAILED" >&2; POST_RC=3
    fi
  done
}

if [ "${DRY_RUN}" = "1" ]; then
  echo "[mc] --dry-run: post-train = merge -> ${WORK}/models/merged_${LINEAGE}_step<N> (EVAL_STEPS=${EVAL_STEPS:-all})"
  echo "[mc] --dry-run: eval = mc.eval {single} parquet:${EVAL_DATA} k=${EVAL_K} seed=${EVAL_SEED}"
  echo "[mc] --dry-run: done."
  exit 0
fi
post_train
if [ "${POST_RC}" != "0" ]; then
  echo "[mc] post-train FAILED (rc ${POST_RC}) — 학습은 끝났다(${TRAIN_DONE}); 재시도는 병합·평가만 돈다" >&2
  exit 3
fi
echo "[mc] done — train + merge + 12k eval 완료"
