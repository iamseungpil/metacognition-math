# Public baselines: published settings vs our shared budget (10-29, read-only pass)

Status: nothing was run. Code and papers were read only.
Code: `/hdd_data/seungpil/ext/self-distillation-analysis` (commit f067e2a, vendored veRL 0.7.0.dev, `loss_mode` in {sdpo, srpo, rlsd, rlrt}).
Papers: RLRT 2605.10781 (Table 5, App. G), RLSD 2604.03128 (sec. 5.1), SDPO 2601.20802 (Table 12), entropy bonus 2506.14758.
Paper text: `/hdd_data/seungpil/tmp/pubpapers/*.txt`.

## 1. What each arm is in the official code

| Arm | Config (`verl/trainer/config/`) | Script used for values | Instruct script exists? |
|---|---|---|---|
| grpo | `baseline_grpo.yaml` | `run_math_grpo_qwen3_4b_base.sh` | no (4B-base values) |
| grpo_eb | none | none | no. Not released (see 3) |
| sdpo | `sdpo.yaml` | `run_math_sdpo_deepseek_r1_distill_7b.sh` (also uses actor.yaml defaults) | no |
| rlsd | `rlsd.yaml` | `run_math_rlsd_qwen3_4b_base.sh` | no (4B-base values; yaml has eps 0.2, decay 50) |
| rlrt | `rlrt.yaml` | `run_math_rlrt_qwen3_4b_instruct.sh` | yes |

## 2. Hyperparameter table (final run values, 10-29)

Rule from the user: all GENERAL hyperparameters equal OUR runs (`mc/run.sh` with the a78m env: `LR=1e-6 LR_SCHED=constant CLIP_HIGH=0.28 MINI_BATCH=16 TRAIN_BATCH=32 KL_COEF=0`, verl defaults for the rest). Only method-defining parts stay as published.
"= ours" means the run value is copied from our launcher/config. Published = Table 5 or the script named in section 1. Launcher: `/hdd_data/seungpil/scratch/analysis/u_checks_0925/a130_pub_train.sh`.

| Hyperparameter | Published (paper Table 5 / script) | Run value (all arms unless noted) | Mark |
|---|---|---|---|
| Train data | DAPO-Math-17k, one user turn | 893 unique problems of `mc_pfx_hedge_route.parquet`, our system+user turn (byte-identical to `turn1_prompt`, checked on all 893) | = ours |
| Prompts per step x rollouts | 256 x 8 | 32 x 8 | = ours |
| PPO mini-batch (prompts) | 128 (2 updates per step) | 16 (2 updates per step) | = ours |
| Steps | 100 | 100 | = ours |
| Max prompt / response | 2048 / 20480 | 2048 / 12288 | = ours |
| Rollout T / top-p / top-k | 1.0 / 1.0 / -1 | 1.0 / 1.0 / -1 | = ours |
| Clip low / high | 0.2 / 0.28 | 0.2 / 0.28 | = ours |
| Loss aggregation | token-mean | token-mean | = ours |
| KL loss | off | off | = ours |
| entropy_coeff | 0 | 0 | = ours |
| Learning rate | grpo/rlsd/rlrt 1e-6, sdpo 1e-5 | 1e-6 for all arms (sdpo too) | = ours (differs from SDPO script) |
| LR schedule / warmup | warmup 10 steps | constant, no warmup | = ours (differs from scripts) |
| Optimizer | AdamW, wd 0.01 | AdamW, wd 0.01 | = ours |
| Grad clip | 1.0 | 1.0 | = ours |
| Advantage std-norm | grpo/sdpo off; rlsd/rlrt on | on for all arms (verl GRPO default, as in our trainer) | = ours (differs from GRPO/SDPO script) |
| Rollout importance sampling | token, clip 2.0 | none (`rollout_is=null`, our verl09 default) | = ours (differs from scripts) |
| Reward | `feedback/math.py`: last `\boxed` in last 100 chars | OUR grader: `mc.grade.grade_math(full response, gold)`, 1/0, via `a130_reward.py` | = ours |
| Teacher weights (sdpo, rlsd, rlrt) | actor.yaml rate 0.0 = frozen initial policy | rate 0.0, frozen initial policy | = published code |
| GRPO+EB (grpo_eb) | not stated in RLRT; [3] gives alpha 0.4, kappa 2 | `A += min(0.4 * H.detach(), abs(A)/2)`, token level, new option `actor.eb_alpha/eb_kappa` (marked A130 in the vendored tree) | method |
| SDPO | JSD alpha 0.5, top-K 100, `is_clip 2`, `dont_reprompt_on_self_success True`, threshold 0.5 | same | published |
| RLSD | lambda 0.5 -> 0 over 50 steps, eps_w 0.2, all rollouts | same | published |
| RLRT | lambda 0.5 -> 0 over 30 steps, eps_w 0.5 (instruct), correct-only reversal, `dont_reprompt_on_self_success False` | same | published |
| Eval during training / logger / ckpt | aime24 every 10 steps; console+wandb; keep all | none; console only; weights at 10, 20, 40, 60, 100, optimizer only in latest | infra |
| Memory settings (not method) | none | actor and ref param offload, optimizer offload, micro-batch 1, gradient checkpointing, vLLM gpu util 0.4, logits only for response tail (`logits_to_keep`, exact same numbers, tested) | infra, same for all arms |

## 3. Entropy bonus (grpo_eb)

- RLRT paper sec. 6.4 compares "GRPO+EB [3]". Reference [3] is Cheng et al. 2506.14758 "Reasoning with Exploration: An Entropy Perspective".
- The paper says only "we additionally implement GRPO with entropy bonus" (App. G). No coefficient appears in the paper (Table 5 has no entropy row). The repo has no EB code or script; `entropy_coeff` is 0 everywhere in it.
- [3] is not a loss-term entropy regulariser. It shapes the advantage: `A_t <- A_t + min(alpha * H_t.detach(), |A_t| / kappa)`, with `kappa = 2` fixed and `alpha = 0.4` for GRPO (alpha 0.1 for PPO). Source: 2506.14758 eq. 5-6 and sec. 5 (line 431 of the text dump).
- Proposal: implement [3] as published (alpha 0.4, kappa 2). It needs per-token entropy in the actor update (extra memory for 12k tokens x 152k vocab; the existing code uses chunked entropy). The lead must confirm: this coefficient is inferred from the cited paper, not stated by the RLRT authors.

## 4. Teacher context, exact text

All teachers keep the system message(s) (`raw_prompt[:-1]`) and rewrite only the last user message, then append the student's own response tokens. Teacher = frozen initial policy (rate 0.0).

- GRPO / GRPO+EB: no teacher.
- SDPO and RLRT (`ray_trainer._maybe_build_self_distillation_batch`): the user turn is `reprompt_template.format(prompt=<problem>, solution=<section>, feedback="")` with
  - `reprompt_template = "{prompt}{solution}{feedback}\n\nCorrectly solve the original question.\n"`
  - `solution_template = "\nCorrect solution:\n\n{successful_previous_attempt}\n\n"`
  - so the user turn is: `<problem>\nCorrect solution:\n\n<full decoded response of one correct sibling>\n\n\n\nCorrectly solve the original question.\n`
  - The sibling is the first rollout in the group with reward >= 0.5 (index order, not random). SDPO excludes the rollout itself (`dont_reprompt_on_self_success True`); a rollout with no other correct sibling gets no distillation (mask 0). RLRT does not exclude itself (`False`): the first correct rollout sees its own answer as "Correct solution". RLRT's `self_distillation_mask` is not used in its loss branch, so a group with no correct rollout uses the plain prompt (its advantage is 0 anyway).
- RLSD (`_build_rlsd_teacher_batch`): `rlsd_template = "{prompt}\n\nThe correct answer is: {ground_truth}"`, so the user turn is `<problem>\n\nThe correct answer is: <gold string>`. No solution.

## 5. How their pipeline differs from ours (what must be adapted)

- Prompt: they take `raw_prompt` from the parquet `prompt` column (list of chat messages) and apply the chat template with `enable_thinking=true` (user.yaml). Qwen3-4B-Instruct-2507's template ignores the kwarg, so system+user rendering should equal `turn1_prompt`. Must be verified by diff in the smoke test.
- Data columns: parquet needs `data_source` in {math, math500, math_dapo, gsm8k} (ours is `dapo`, map to `math_dapo`), `reward_model.ground_truth` (string), `extra_info` dict (reward calls `extra_info.get("split")`), `prompt` as messages. Our `gold` column is already a string.
- Reward: their grader is strict about the last 100 characters having a `\boxed{}`. Ours (`mc.grade`) may accept more. Keeping theirs is the faithful choice; the difference should be reported, not hidden.
- Validation: `val_files` is aime24, `test_freq 10`; we disable it.
- Storage and process hazards in their scripts:
  - They start ray with `--temp-dir=/tmp/ray_*` (violates the storage rule) and run `ray stop --force` (kills every ray on the box). Do not use the scripts; call `python -m verl.trainer.main_ppo --config-name <cfg> ...` directly (this is all `training/verl_training.sh` does) with `RAY_TMPDIR` under `/hdd_data/seungpil/tmp/`.
  - `user.yaml` needs env `WORKSPACE_DIR`, `TASK`, `CKPT_DIR`, `EXPERIMENT`, `WANDB_PROJECT` (any dummy name; no key). Set `trainer.logger=['console']`, `WANDB_MODE=disabled`, `SKIP_INSTALL=true` (scripts `pip install` otherwise).
  - Checkpoint default keeps every 10 steps with optimizer (about 48 GB per step for 4B in fp32 + Adam). Need a prune step in the launcher.
- Checkpoint layout: FSDP `global_step_N/actor/` with `model_world_size_1_rank_0.pt`, optimizer/extra shards and `huggingface/`. Their README merges it with `python -m verl.model_merger merge --backend fsdp --local_dir .../actor`. That is the same call our `mc.rollout.merged_model()` makes, so `a117_full_eval.sh NAME ACTOR_DIR` should accept it if the directory is `<lineage>/global_step_N/actor`. Not yet tested (the merger in verl 0.9 reading a 0.7-era checkpoint is the only open point).
- Memory on one H100: the teacher is a second 4B copy (ref module), plus the teacher forward over up to about 14.5k tokens (prompt + sibling response + response). Our budget stays under `max_reprompt_len` (22528 / 8704), so no truncation of the generation header. Needs offload flags as in `mc/run.sh`.
- Teacher's extra forward per micro-batch makes the three teacher arms slower than GRPO. No timing was measured.

## 6. Contradictions found (paper vs code, or paper vs paper)

1. Response length: Table 5 and `user.yaml` say 20480 and every yaml has `max_model_len: 10240`, but `vllm_async_server.py` overwrites `max_model_len` with the model's max positions (262144), so their effective cap was 20480. In our run that overwrite needs 36 GB of KV cache for one sequence, so we keep the configured value (marked A130 in the vendored tree).
2. Teacher update: code and RLRT Table 5 = 0.0 (frozen initial policy). SDPO paper Table 12 = EMA 0.05 (8B). RLSD paper = hard sync every 10 steps. I followed the code and RLRT Table 5, since RLRT is the comparison source. The lead should confirm.
3. RLSD: task spec says "teacher sees only gold final answer"; code agrees. Task spec "eps 0.2, lambda 0.5 over 50 steps" agrees with `rlsd.yaml` and the RLSD paper.
4. SDPO `success_reward_threshold` is 0.5 in actor.yaml while the dataclass default is 1.0. Hydra yaml wins, so 0.5. Rewards are 0 or 1, so no effect.
5. `requirements.txt` pins differ from `setup.sh` (vllm 0.15.1, torch 2.7.0, flash-attn 2.8.1; setup.py says torch 2.9.1, vllm <= 0.12). The official environment is not one consistent set.

## 7. Can the verl09 env run it?

Probably not as is. verl09 has verl 0.9.0, vllm 0.20.2, torch 2.11, transformers 5.10.4, ray 2.58. The vendored tree is verl 0.7.0.dev written for vllm 0.8.5 to 0.12 (setup.sh: 0.15.1), transformers 4.57.1, ray 2.53. Its `vllm_async_server.py` imports engine internals (`EngineCoreProc`, `CoreEngineProcManager`, `vllm.v1.worker.worker_base`, `GrammarOutput`) that change between vllm releases; the symbols still exist in 0.20.2 by grep, but this is not proof they work. transformers 5 is a second risk. Not tested (no run in this pass).

Two ways forward, for the lead to choose:
- A (higher fidelity): new venv `/hdd_data/seungpil/envs/sdanalysis` with the repo's own pins (transformers 4.57.1, ray 2.53, tensordict 0.10, vllm 0.15.1 or <= 0.12, matching torch, flash-attn 2.8.1). Costs a build and an H100 check.
- B (lower risk of env failure, lower fidelity): port the self-distillation patch (about 5 files: `core_algos.py` loss and RLSD weighting, `dp_actor.py` teacher branch, `ray_trainer.py` teacher batch builder and lambda, `workers/config/actor.py`, `fsdp_workers.py` teacher init) onto verl 0.9.0 in the verl09 env. Our `mc/` already runs custom code on that stack, but then it is no longer "their original code".

## 8. Implementation status (10-29, after the approved build)

- Env: `/hdd_data/seungpil/envs/sdanalysis` (uv, Python 3.12, torch 2.9.1+cu128, vllm 0.15.1, transformers 4.57.1, ray 2.53, tensordict 0.10, flash-attn 2.8.1 prebuilt wheel, repo installed editable). Grader versions are ours (math-verify 0.9.0, latex2sympy2_extended 1.11.0).
- Files: launcher `a130_pub_train.sh`, data builder `a130_build_data.py` (893 unique problems -> `pub_train_hedgeprobs.parquet`), reward `a130_reward.py`, all in `/hdd_data/seungpil/scratch/analysis/u_checks_0925/`.
- Edits inside the vendored tree (all marked `[A130]`, none change a method's maths):
  - GRPO+EB option `actor.eb_alpha/eb_kappa` (new, method).
  - Teacher-prompt dump at step 1 (`A130_DUMP_TEACHER`, debug).
  - vLLM `max_model_len` is kept when set (official code overwrote it with 262144).
  - Memory only: lm_head logits for the response tail only (`logits_to_keep`; exact equality tested on a tiny model), Adam states stepped chunk by chunk from CPU (exact equality tested), `empty_cache` before the step.
- Smoke format: 2 steps, 4 prompts x 8 rollouts (`SMOKE_TB`), real 12,288-token budget.
- Smoke results with the intermediate memory code (before the chunked Adam step): rlsd, rlrt, sdpo, grpo_eb finished 2 steps with finite loss, entropy logged, mean response about 6,000 tokens (max 12,288). grpo hit an out-of-memory error in the optimizer step (borderline memory). Teacher text confirmed for rlsd (gold answer only), rlrt and sdpo (`Correct solution:` + a correct sibling, then `Correctly solve the original question.`).
- rlrt checkpoint (step 2, save on): `global_step_2/actor` has `model_world_size_1_rank_0.pt`, `optim_...`, `extra_state_...`, `fsdp_config.json`, `huggingface/`. `mc.probe --merge_only` (the merge inside `a117_full_eval.sh`) produced an 8 GB bf16 safetensors model with the same 398 keys as the base model. No change to a117 is needed. Checkpoint size: about 16 GB per kept weights step, about 47 GB for the latest (with optimizer).

## 9. Original-code check (10-30)

- SDPO: vendored = fork of official lasgroup/SDPO (HEAD 7c457fc). Teacher text, sibling choice, self-exclusion and loss are the same. **Teacher weights differ:** official EMA rate 0.05 (actor.yaml, paper Table 12). Ours is frozen 0.0, which is what RLRT's own SDPO baseline used.
- RLSD: official iie-ycx/RLSD (EasyR1, vision-language example; found via the HF paper page, not confirmed by the authors). Vendored code is a reimplementation.
  - **Teacher text differs:** official is the bare question + "Here is a reference solution:\n{gold}\n\nAfter understanding the reference solution, please try to solve this problem using your own approach below." Ours is "{prompt}\n\nThe correct answer is: {gold}".
  - **Teacher weights differ:** official hard-syncs to the actor every 10 steps (paper; code 20). Ours never syncs.
  - λ 0.5→0 over 50 steps and ε_w 0.2 match the paper (code 60 steps).
- RLRT: vendored = official (same first author). No change.
- Jobs on hold until decided: pub_sdpo_s5, pub_rlsd_s3 (resume), pub_rlsd_s5. pub_sdpo_s3 (frozen teacher, 100 steps) is kept as the "RLRT-protocol SDPO" row.
- 10-30 구현: new arms `sdpo_ema` (teacher EMA 0.05) and `rlsd_paper` (config `rlsd_paper.yaml`: paper teacher text, frozen teacher hard-synced to the actor every 10 steps, rebuilt from the actor on resume). Old arms unchanged (command cmp-identical). Review: the teacher forward uses `teacher_module = ref_module_fsdp`, so the sync changes the RLSD teacher. Pending: EMA teacher checkpointing for exact resume, 2-step GPU smoke tests.
- 10-30 18:1x correction (code read, smoke failure): in the vendored legacy worker path only `sdpo` gets the colocated ref module (`main_ppo.py` `self_distillation_needs_ref = loss_mode == "sdpo"`). For `rlsd` and `rlrt` the worker role is ActorRollout, `teacher_module` stays None and the teacher forward falls back to the actor itself: **the RLSD/RLRT teacher is the current policy (shared parameters)**, not the frozen initial model. This matches both papers ("teacher and student share parameters"). So: RLRT runs = official behaviour; the old `rlsd` arm (.439) had a live shared-parameter teacher, not a frozen one; RLSD paper = shared model synced every 10 steps and frozen in between → `rlsd_paper` now requests the colocated ref module ([A130] in `main_ppo.py`) so it has a separate teacher to sync.
