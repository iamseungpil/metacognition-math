#!/usr/bin/env bash
# a176 (11-06): COPY of a153_pub_train.sh for THINKING mode; only changes (all default to a153 when unset): PUB_THINK=true -> data.apply_chat_template_kwargs.enable_thinking=true
#   (rollouts and the RLSD/SDPO/RLRT teacher prompts, which read the same kwarg); RESP_LEN -> max_response_length and max_model_len = 2048 + RESP_LEN + 256;
#   SDPO/RLRT arms (their teacher reprompt carries a successful sibling solution): RESP_LEN set -> max_reprompt_len = max(22528, RESP_LEN + 6144) (no truncation of a
#   whole solution); PUB_THINK=true -> remove_thinking_from_demonstration=True (their option for thinking models: the demonstration is the text after </think>,
#   like a 4B-Instruct solution; keeps teacher inputs inside the 40,960-token window).
# a153 (10-31): COPY of a141_pub_train.sh; only change: RLRT_EPS env (RLRT epsilon_w, default 0.5 = a141) - the chain passes 0.2 for Qwen3-8B (published value).
# a141 (10-31): COPY of a130_pub_train.sh with env overrides (a130 itself is untouched; with none of them set the trainer command is byte-identical to a130's).
#   MODEL_PATH (already in a130) · PUB_DATA=<train parquet> · LPFX=<lineage prefix, e.g. q17_ -> checkpoints/pub/q17_rlrt_s3, log pub_q17_rlrt_s3.log> · N_GPUS=<gpus per node, default 1> · VLLM_UTIL (already in a130) · KEEP_STEPS (default "10 20 40 60 100").
#   N_GPUS>1 needs a queue job that really owns that many GPUs (gpu_queue.py workers give one: CUDA_VISIBLE_DEVICES=<gpu>).
# a130 (10-29): public baselines under ONE shared budget, original code (beanie00/self-distillation-analysis, vendored veRL 0.7.0.dev).
#   usage: ARM=grpo|grpo_eb|sdpo|sdpo_ema|rlsd|rlsd_paper|rlrt SEED=3 [STEPS=100] [SMOKE=1] [SMOKE_SAVE=1] bash a130_pub_train.sh   (submit through the GPU queue only)
# Shared budget: 32 prompts x 8 rollouts, PPO mini-batch 16 prompts, max prompt 2048 / response 12288, T=1.0, clip .2/.28, token-mean, KL 0, 1 GPU.
# General hyperparameters = OURS (lr 1e-6 constant, std-norm on, ...); only method-defining parts stay original (docs/paper_notes/baselines_config_1029.md). Reward = OUR grader (a130_reward.py).
# Resume: same command (trainer.resume_mode=auto). Checkpoints: actor weights kept at steps 10 20 40 60 100, optimizer only in the latest.
# [A130 10-30] sdpo_ema = sdpo with EMA teacher rate 0.05 (official lasgroup/SDPO); rlsd_paper = rlsd with the paper's teacher text and teacher<-actor hard sync every 10 steps (config rlsd_paper.yaml).
# [a267 12-13] PUB_LR=<lr> -> actor_rollout_ref.actor.optim.lr (unset = 1e-6 = the old command byte for byte); for SDPO's public value 1e-5 (sdpo.yaml, RLRT Table 5).
# [a266 12-12] PUB_WARMUP=N -> actor_rollout_ref.actor.optim.lr_warmup_steps=N (public run scripts: 10); unset/0 = the old command byte for byte. [a266b] PUB_RIS / PUB_STDNORM likewise (unset = old command).
# [a268 12-13] ARM=opsd (On-Policy Self-Distillation, the a218 way): sdpo loss path, frozen initial teacher, every row's demonstration = fixed reference from OPSD_REFS=<json> (required, built by a268_opsd_data.py); other arms unset OPSD_REF_JSON.
# PRINT_CMD=1: print the trainer command and exit (no dirs created, nothing deleted, no job).
# [A130 10-30b] SMOKE_STEPS=N (default 2) sets the smoke length (resume test); A130_EXTRA="k=v k=v" appends hydra overrides; teacher_ema.pt (EMA teacher of sdpo_ema) is stripped from non-latest steps like optim_*.
# SMOKE=1: 2 steps of 4 prompts (SMOKE_TB), no save (SMOKE_SAVE=1 saves at step 2 to test the eval loader). Console log only; no wandb/git/HF.
set -euo pipefail
ARM=${ARM:?ARM}; SEED=${SEED:?SEED}; STEPS=${STEPS:-100}; SMOKE=${SMOKE:-0}; SMOKE_SAVE=${SMOKE_SAVE:-0}
ROOT=${RLBT_ROOT:?source scripts/exp/paths.sh}; D=${RLBT_WORK:?source scripts/exp/paths.sh}; HERE=$(cd "$(dirname "$0")" && pwd)   # configs/paths.yaml: `source scripts/exp/paths.sh` sets RLBT_*; unset = the original server
SD=${RLBT_EXT_VERL:?source scripts/exp/paths.sh}; E=${RLBT_ENV_PUB:?source scripts/exp/paths.sh}
[ "${PUB_THINK:-false}" != true ] || export MC_THINK=1   # 12-16: thinking runs grade only the text after </think> (a130_reward.py -> mc.grade; unset = as before)
MODEL=${MODEL_PATH:-$D/models/Qwen3-4B-Instruct-2507}; DATA=${PUB_DATA:-$D/data/pub_train_hedgeprobs.parquet}
KEEP="${KEEP_STEPS:-10 20 40 60 100}"   # [a141] KEEP_STEPS="20 40 60 100" for 8B (fp32 step = 33 GB); default = a130
LINEAGE="${LPFX:-}${ARM}_s${SEED}"; SAVE_FREQ=${SAVE_FREQ:-10}; TB=32; MB=16
if [ "$SMOKE" = 1 ]; then STEPS=${SMOKE_STEPS:-2}; TB=${SMOKE_TB:-4}; MB=$((TB / 2)); LINEAGE="${LINEAGE}_smoke"; SAVE_FREQ=-1; [ "$SMOKE_SAVE" = 1 ] && SAVE_FREQ=2; fi
CKPT=${RLBT_CKPT_PUB:?source scripts/exp/paths.sh}/$LINEAGE; LOG=$D/logs/pub_$LINEAGE.log
[ -s "$DATA" ] || { echo "[a130] FATAL: $DATA missing - run a130_build_data.py" >&2; exit 1; }
if [ "${PRINT_CMD:-0}" != 1 ]; then mkdir -p "$CKPT" "$D/logs"; [ "$SMOKE" = 1 ] && rm -f "$LOG"; echo "[a130] lineage dir: $CKPT"; fi   # [A130] PRINT_CMD=1 = dry run, no side effects

# ---- method-specific values: exactly their scripts / Table 5 (rlrt: instruct script; others: base / R1 scripts, no instruct script exists) ----
SDCFG=(); EXTRA=(); CONFIG=baseline_grpo
case "$ARM" in sdpo|rlsd|rlrt|rlsd_paper|opsd)   # frozen initial policy as teacher (their actor.yaml teacher_update_rate 0.0; RLRT Table 5)
  SDCFG=(actor_rollout_ref.actor.self_distillation.teacher_update_rate=0.0 actor_rollout_ref.actor.self_distillation.include_environment_feedback=False) ;;
  sdpo_ema)   # [A130 ADDED] official SDPO actor.yaml / paper Table 12: EMA teacher, rate 0.05
  SDCFG=(actor_rollout_ref.actor.self_distillation.teacher_update_rate=0.05 actor_rollout_ref.actor.self_distillation.include_environment_feedback=False) ;; esac
case "$ARM" in
  grpo)    ;;                                                  # baseline_grpo.yaml: std-norm off, no teacher
  grpo_eb) EXTRA=(actor_rollout_ref.actor.eb_alpha=0.4 actor_rollout_ref.actor.eb_kappa=2.0) ;;   # [A130 ADDED] 2506.14758 eq.5-6 advantage shaping
  sdpo|sdpo_ema|opsd) CONFIG=sdpo                                # JSD 0.5, top-K 100, is_clip 2 (sdpo.yaml)
           EXTRA=(actor_rollout_ref.actor.self_distillation.distillation_topk=100 actor_rollout_ref.actor.self_distillation.alpha=0.5
                  actor_rollout_ref.actor.self_distillation.dont_reprompt_on_self_success=True) ;;
  rlsd|rlsd_paper) CONFIG=rlsd; if [ "$ARM" = rlsd_paper ]; then CONFIG=rlsd_paper; fi   # [A130] rlsd_paper.yaml: paper teacher text + teacher_sync_interval 10
                                                  # eps_w .2, lambda .5 -> 0 over 50 steps, std-norm on, teacher sees gold answer only
           EXTRA=(actor_rollout_ref.actor.self_distillation.epsilon_w=0.2 actor_rollout_ref.actor.self_distillation.rlsd_lambda_init=0.5
                  actor_rollout_ref.actor.self_distillation.rlsd_lambda_decay_steps=50) ;;
  rlrt)    CONFIG=rlrt                                         # instruct script: eps_w .5, lambda .5 -> 0 over 30 steps, correct-only reversal
           EXTRA=(actor_rollout_ref.actor.self_distillation.epsilon_w=${RLRT_EPS:-0.5} actor_rollout_ref.actor.self_distillation.rlsd_lambda_init=0.5
                  actor_rollout_ref.actor.self_distillation.rlsd_lambda_decay_steps=30 actor_rollout_ref.actor.self_distillation.reweight_correct_only=true
                  actor_rollout_ref.actor.self_distillation.dont_reprompt_on_self_success=False) ;;
  *) echo "[a130] FATAL: ARM=$ARM" >&2; exit 1 ;;
esac

case "$ARM" in sdpo|sdpo_ema|rlrt|opsd) [ -z "${RESP_LEN:-}" ] || EXTRA+=(actor_rollout_ref.actor.self_distillation.max_reprompt_len=$(( RESP_LEN + 6144 > 22528 ? RESP_LEN + 6144 : 22528 )))   # [a176]
  [ "${PUB_THINK:-false}" != true ] || EXTRA+=(actor_rollout_ref.actor.self_distillation.remove_thinking_from_demonstration=True) ;; esac   # [a176] their option for thinking models: demo = text after </think>
if [ -n "${A130_EXTRA:-}" ]; then read -ra _xo <<<"$A130_EXTRA"; EXTRA+=("${_xo[@]}"); fi   # [A130] extra hydra overrides (smoke tests); empty = unchanged

# ---- environment: everything on /hdd_data, own ray (never touch other rays), no wandb ----
export PATH="$E/bin:$PATH" VIRTUAL_ENV="$E" PYTHONPATH="$SD"
export HF_HOME=$D/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled
export TMPDIR=/dev/shm/seungpil_pub/$LINEAGE TORCHINDUCTOR_CACHE_DIR=$ROOT/cache/torchinductor TRITON_CACHE_DIR=$ROOT/cache/triton VLLM_CACHE_ROOT=$ROOT/cache/vllm
export RAY_TMPDIR=${RLBT_RAY_TMP:-$ROOT/tmp/ray_pub}/$(printf '%s' "$LINEAGE" | md5sum | cut -c1-8)   # short path (unix socket limit)
if [ "${PRINT_CMD:-0}" != 1 ]; then mkdir -p "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT" "$RAY_TMPDIR"; fi   # [A130]
unset RAY_ADDRESS VLLM_ATTENTION_BACKEND || true
export VLLM_USE_V1=1 PYTHONUNBUFFERED=1 RAY_enable_worker_prestart=0 RAY_prestart_worker_first_driver=0
export WORKSPACE_DIR=$SD TASK=data/math CKPT_DIR=${RLBT_CKPT_PUB:?source scripts/exp/paths.sh} EXPERIMENT=$LINEAGE WANDB_PROJECT=none   # user.yaml reads these
if [ "$ARM" = opsd ]; then [ -n "${OPSD_REFS:-}" ] || { echo "[a268] FATAL: ARM=opsd needs OPSD_REFS=<reference json> (built by a268_opsd_data.py; no default)" >&2; exit 1; }
  [ -s "$OPSD_REFS" ] || { echo "[a268] FATAL: OPSD_REFS=$OPSD_REFS missing or empty - run a268_opsd_data.py" >&2; exit 1; }; export OPSD_REF_JSON=$OPSD_REFS; else unset OPSD_REF_JSON || true; fi   # [a268]
export A130_DUMP_TEACHER=$D/logs/pub_$LINEAGE.teacher.jsonl; if [ "${PRINT_CMD:-0}" != 1 ]; then rm -f "$A130_DUMP_TEACHER"; fi   # step-1 decoded teacher prompts (debug)
ulimit -c 0
df -h / | tail -1

[ -n "${ATTN:-}" ] || python -c "import flash_attn" 2>/dev/null || ATTN=sdpa   # no flash-attn build on aarch64: PyTorch attention

# ---- checkpoint pruning: weights at KEEP steps, optimizer/extra only in the latest COMPLETE step (latest_checkpointed_iteration.txt) ----
prune() {
  local f=$CKPT/latest_checkpointed_iteration.txt s d; [ -s "$f" ] || return 0; local latest; latest=$(cat "$f")
  for d in "$CKPT"/global_step_*; do [ -d "$d" ] || continue; s=${d##*_}; [ "$s" -lt "$latest" ] || continue
    # [A130] teacher_ema.pt (EMA teacher, ~16 GB) is stripped from non-latest kept steps like the optimizer state
    case " $KEEP " in *" $s "*) rm -f "$d"/actor/optim_* "$d"/actor/extra_state_* "$d"/actor/teacher_ema.pt "$d"/data.pt ;; *) rm -rf "$d" ;; esac
  done
}

. "$HERE/ckpt_stage.sh"   # the trainer saves to node memory; whole steps are copied to $CKPT in the background
RL=${RESP_LEN:-12288}; MML=$((2048 + RL + 256))
CMD=(python -u -m verl.trainer.main_ppo --config-name "$CONFIG"
  max_model_len=$MML actor_rollout_ref.rollout.max_model_len=$MML actor_rollout_ref.rollout.max_num_batched_tokens=$MML
  data.train_files="['$DATA']" data.val_files="['$DATA']" data.train_batch_size=$TB data.seed=$SEED
  data.max_prompt_length=2048 data.max_response_length=$RL data.apply_chat_template_kwargs.enable_thinking=${PUB_THINK:-false}
  actor_rollout_ref.model.path=$MODEL ${ATTN:+"+actor_rollout_ref.model.override_config.attn_implementation=$ATTN"}
  actor_rollout_ref.actor.optim.lr=${PUB_LR:-1e-6} actor_rollout_ref.actor.optim.lr_warmup_steps=${PUB_WARMUP:-0} actor_rollout_ref.actor.optim.lr_scheduler_type=constant actor_rollout_ref.actor.optim.override_optimizer_config='{foreach:false}'   # = ours (LR=1e-6, constant, no warmup)
  algorithm.norm_adv_by_std_in_grpo=${PUB_STDNORM:-True} algorithm.rollout_correction.rollout_is=${PUB_RIS:-null}   # = ours by default (std-norm on, no rollout IS); [a266b 12-12] public values: PUB_RIS=token (all arms; threshold 2.0 is in their yaml), PUB_STDNORM=False (baseline_grpo.yaml)
  actor_rollout_ref.actor.clip_ratio_low=0.2 actor_rollout_ref.actor.clip_ratio_high=0.28 actor_rollout_ref.actor.loss_agg_mode=token-mean actor_rollout_ref.actor.grad_clip=1.0
  actor_rollout_ref.actor.ppo_mini_batch_size=$MB actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
  actor_rollout_ref.rollout.n=8 actor_rollout_ref.rollout.temperature=1.0 actor_rollout_ref.rollout.val_kwargs.n=1
  actor_rollout_ref.rollout.gpu_memory_utilization=${VLLM_UTIL:-0.4} actor_rollout_ref.rollout.enforce_eager=${ENFORCE_EAGER:-false}
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=${OFFLOAD:-true} actor_rollout_ref.actor.fsdp_config.param_offload=${OFFLOAD:-true} actor_rollout_ref.ref.fsdp_config.param_offload=${OFFLOAD:-true}   # 1x80GB: memory only; OFFLOAD=false VLLM_UTIL=0.7 = faster on 96 GB GPUs, same method
  actor_rollout_ref.actor.entropy_from_logits_with_chunking=true
  actor_rollout_ref.actor.use_kl_loss=false actor_rollout_ref.actor.entropy_coeff=0
  custom_reward_function.path=$HERE/control_reward.py custom_reward_function.name=compute_score
  trainer.n_gpus_per_node=${N_GPUS:-1} trainer.nnodes=1 trainer.project_name=none trainer.experiment_name=$LINEAGE trainer.group_name=pub
  "trainer.logger=['console']" trainer.default_local_dir=$(stage_dir "$CKPT") trainer.resume_mode=auto trainer.max_actor_ckpt_to_keep=null
  trainer.save_freq=$SAVE_FREQ trainer.test_freq=0 trainer.val_before_train=False trainer.total_training_steps=$STEPS
  +ray_kwargs.ray_init._temp_dir=$RAY_TMPDIR
  ${SDCFG[@]+"${SDCFG[@]}"} ${EXTRA[@]+"${EXTRA[@]}"})
if [ "${PRINT_CMD:-0}" = 1 ]; then [ "$ARM" != opsd ] || echo "OPSD_REF_JSON=$OPSD_REF_JSON"; printf '%s\n' "ARM=$ARM CKPT=$CKPT"; printf '%q ' "${CMD[@]}"; echo; exit 0; fi   # [A130] dry run
cd "$SD"
(while sleep 60; do prune; done) & PRUNER=$!
stage_start "$CKPT" "$KEEP"
trap 'kill $PRUNER 2>/dev/null || true; stage_clean; rm -rf "$TMPDIR"' EXIT
echo "[a130] ARM=$ARM SEED=$SEED STEPS=$STEPS config=$CONFIG log=$LOG"
rc=0; "${CMD[@]}" 2>&1 | tee -a "$LOG" || rc=$?
stage_finish || rc=1
kill $PRUNER 2>/dev/null || true; prune
echo "[a130] done rc=$rc lineage dir: $CKPT"; du -sh "$CKPT" 2>/dev/null || true
exit $rc
