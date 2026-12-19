# scripts/exp — experiments as table rows

## Files
| File | Purpose |
| --- | --- |
| `experiments.tsv` | One row = one training run: hypothesis, base row, method, data, cap, steps, keeps, seed, model, env, priority, pass rule, status. |
| `analyses.tsv` | Records of analysis, data and smoke jobs (not training runs). |
| `train.sh` | Training entry point: `train.sh NAME [--print|--dry|--submit]`; runs `exp.py`. |
| `exp.py` | Reads a row (with `^` inheritance from its base row), builds the command, prints it or submits it to the GPU queue. |
| `rlbt.sh` | The RLBT launcher: stage A (steps 1-10) and stage B (to LSTEPS) on `mc/run.sh SPONT_PFX`; keeps checkpoints, stop rule. |
| `eval.sh` · `eval_generate.py` | Evaluate one model on test sets: generate on the GPU, grade on the CPU, wait for the grades. |
| `control.sh` · `control_reward.py` | The controls (GRPO, RLSD, RLRT, SDPO, OPSD) and RLBT v3, run with the public RLRT code; the grader that code calls. |
| `place.sh` | Put downloaded checkpoints and data where the launchers look for them (links; a resume state is copied). |
| `eqstep.py` | Equal-step table of the 200-step arms: 5-set mean by step (4 and 16 samples per problem). |
| `curve.py` | Learning curves from the one-set evaluation summaries: one CSV and one PNG. |
| `an_token_budget.py` | Accuracy at an equal test-token budget from existing evaluation outputs (no generation). |
| `an_token_budget_fig.py` | Figure of that table: 5-set accuracy against the answer-token budget, one line per method (needs the `pbanana` Python). |
| `paths.py` / `paths.sh` | Read `configs/paths.yaml` (+ `paths.local.yaml`, `RLBT_*` env): every path and checkpoint location in one place. Other server: `docs/CHECKPOINTS.md`. |
| `hf_fetch.py` | Downloads checkpoints and data from Hugging Face into the paths of `configs/paths.yaml` (`--list`, `--dry`, registry names). |
| `an_why_wrong.py` | Why answers are wrong, from stored evaluation texts (no generation): cut, kept a wrong first answer, changed to another wrong one, out of reach in K tries, same wrong value again. |
| `an_think_format.py` | CPU check of stored thinking-mode answers: how often the first box is inside the thinking block (run before thinking-mode RLBT). |
| `ckpt_stage.sh` | Saving for both trainers: a step is written to node memory, copied to `/scratch` in the background, and counts as saved only when it is whole. |
| `hf_sync.py` | Backs up the public-setting runs to Hugging Face and checks sizes and hashes; `--ckpt` sends saved steps and can then delete the local ones. |
| `eval_todo.py` | List the evaluations still missing (by samples, sets, steps, models) as a LIST for `eval:LIST` / `fill.sh`. |
| `status.py` | Reward, cut share, length, entropy and time of the last step of every run. |
| `cut_check.py` · `size_check.sh` | Before a new model size: where to end the first attempt (thinking on and off), then the first attempts, the cut and two RLBT steps. |
| `../slurm/node.sh` | One Slurm job on one node: `train:ROW@GPUS`, `smoke:ROW@GPUS` (two steps, nothing kept), `eval:LIST`; one task per GPU group. |
| `../slurm/train_nodes.sh` | Several training rows in one job, one node each (the account may run 5 jobs at a time). |
| `../slurm/eval_nodes.sh` · `eval_worker.sh` | Evaluations on several nodes; a worker takes the next unclaimed line of the lists. |
| `../slurm/fill.sh` | Start evaluation workers on the idle GPUs of a running job. |
| `../slurm/wait_for.sh` | Background watcher: wait until a file appears, a log line matches or enough paths exist, then print which (no Slurm queries). |
| `../slurm/freeze.sh` | Put the last commit into the frozen copy a job runs from (never while that copy runs). |
| `README.md` | This file. |

## Entry points
- Paths: every folder comes from `configs/paths.yaml` (+ `configs/paths.local.yaml` on this server, `RLBT_*` overrides) via `source scripts/exp/paths.sh`;
  scripts stop with "source scripts/exp/paths.sh" when a path is missing instead of guessing one. Slurm scripts run from the code copy they were
  submitted from. The one exception is the `#SBATCH --output` log folder in `scripts/slurm/*.sh` (Slurm reads it before any script runs): change it there or pass `sbatch -o`.
- Training: `train.sh NAME` -> `exp.py` -> `rlbt.sh` (methods `rlbt`, `ctrl_cont`) or the run copy
  `scripts/exp/control.sh` (methods `pub_<arm>`, `stage2_grpo`;
  external veRL at `ext_verl` in `configs/paths.yaml`). Method `cont` uses the closed `archive/launch_closed_1217/a225_round_coef.sh`.
- Evaluation: `scripts/exp/eval.sh NAME ACTOR_OR_MODEL_DIR set...` (`PROMPT_VARIANT` required, `EVAL_K` = samples per problem).
- Slurm (KISTI Hangang): `sbatch -J NAME --gres=gpu:4 scripts/slurm/node.sh train:ROW eval:LIST ...` runs one task per GPU; submit the same command again to continue a run.
- Tables: `eqstep.py`, `curve.py`, `an_token_budget.py`, `an_why_wrong.py`.
- Backup: `hf_sync.py`.

## Run a row
```
scripts/exp/train.sh NAME            # print the queue command, the base row and the pass rule
scripts/exp/train.sh NAME --dry      # PRINT_CMD=1 dry run: lineages and both stage commands; no GPU, nothing written
scripts/exp/train.sh NAME --submit   # submit to the GPU queue (priority = prio column)
```
Before `--submit` (docs/INTENT.md §7-1): look for the knob in `docs/TRIED_AXES_1205.md` and the ledger, write the hypothesis
and pass rule, compare `--dry` with the base row's `--dry` (every differing token is the one change), and read the step-1 and
step-10 metrics against the base row. `python3.12 scripts/exp/status.py [ROW]` prints reward, cut share, length, entropy and time per step of every run. Step metrics: RLBT rows in `logs/queue_<NAME>.log` (`[MC][PFX] step=` lines);
public rows in `logs/pub_<LPFX><arm>_s<seed>.log`.

## Add an experiment = add one row
Copy the base row, set `base` to it, write `^` for every column that stays the same and change one thing.
Columns (tab-separated, 14 fields, `-` = none/default):
- `name` queue job name (`rl_<what changes>_s<seed>_L<steps>`) · `hyp` one-line hypothesis · `base` base row
- `method` `rlbt` · `ctrl_cont` (rlbt with the teacher off) · `stage2_grpo` / `pub_<arm>` · `cont` · `-` (not runnable)
- `data` parquet (name under scratch/data or absolute) · `cap` continuation/response cap · `steps` last step
- `keeps` kept steps · `seed` · `model` start model under scratch/models (`-` = Qwen3-4B-Instruct-2507)
- `env` KEY=VAL tokens; `^ K=V` = base env plus these. For rlbt rows PFX_*/MC_*/KL_COEF go to the trainer (VX);
  other keys are rlbt.sh knobs (VNAME VTAG TCTX COEF_A COEF_B TRUNC CHI BW REPC LRV ROLLN WKEY BN CUT_MAX CONFIG_NAME FROM).
- `prio` queue priority · `pass` pass rule written before the run · `status` state or result (text only; no code reads it)

Old launchers are in `archive/` (the last ones in `archive/launch_closed_1217/`); new experiments do not add launchers.

## Continue on another machine (12-15 handover)
Paths and downloads: `docs/CHECKPOINTS.md` (write `configs/paths.local.yaml`, then `python3 scripts/exp/hf_fetch.py v3_start`). Where things are: `docs/STRUCTURE.md`. Plan: top of `docs/INTENT.md`. Short form:
- Checkpoints: public HF model repo `iamseungpil/rlbt-w200-ckpt`. `resume/<VERSION>/global_step_N/` = full state (model, optimizer, `data.pt`); `raw_fp32/<VERSION>/step_NNN/` = model only; top-level `<NAME>_stepN/` = merged models for evaluation.
- Versions: `RLBT_v1_cont_coef1to025` (row `rl_W_rlbt_s3_L200`, done) · `RLBT_v2_mix_decay30_to_grpo` (row `rl_Wmix_rlbt_s3_L200`, saved step 30) · `RLBT_v3_2stage_v1step20_then_grpo` (row `rl_W2s_rlbt20grpo_s3_L180`, not started; see `tasks/todo.md`) · `GRPO` 200 · `RLRT` 190 · `RLSD` 200 (done) · `SDPO` 180 · `OPSD` 170.
- Resume a control: put the state at `checkpoints/pub/W200_<arm>_s3/global_step_N`, write N into `latest_checkpointed_iteration.txt` there, run `bash scripts/exp/train.sh rl_W_<arm>_s3_L200 --submit` (resume is automatic; `--print` shows the command).
- Resume RLBT v2: put the state in the stage-B lineage folder (name in `docs/INTENT.md`), write 30 (the last saved step) into `latest_checkpointed_iteration.txt`, run `bash scripts/exp/train.sh rl_Wmix_rlbt_s3_L200 --submit`. `RUN_ENV.txt`, `FIRST_REF_PFX.json` and the folder name are on HF under `resume/<VERSION>/lineage/`; package lists under `env/`.
- Evaluate: `PROMPT_VARIANT=base_boxed EVAL_K=4 bash scripts/exp/eval.sh NAME MODEL_DIR aime24` (sets: aime24 aime25 aime26 hmmt25 hmmt26; `EVAL_K=16` for the judgment), then `python scripts/exp/eqstep.py`.
