# scripts/exp — experiments as table rows

## Files
| File | Purpose |
| --- | --- |
| `experiments.tsv` | One row = one training run: hypothesis, base row, method, data, cap, steps, keeps, seed, model, env, priority, pass rule, status. |
| `analyses.tsv` | Records of analysis, data and smoke jobs (not training runs). |
| `train.sh` | Training entry point: `train.sh NAME [--print|--dry|--submit]`; runs `exp.py`. |
| `exp.py` | Reads a row (with `^` inheritance from its base row), builds the command, prints it or submits it to the GPU queue. |
| `rlbt.sh` | The RLBT launcher: stage A (steps 1-10) and stage B (to LSTEPS) on `mc/run.sh SPONT_PFX`; keeps checkpoints, stop rule. |
| `eval.sh` | Older one-set evaluation wrapper (u_checks `a232b_one_set_eval.sh`); only held jobs use it. |
| `eqstep.py` | Equal-step table of the 200-step arms: 5-set mean by step (4 and 16 samples per problem). |
| `curve.py` | Learning curves from the one-set evaluation summaries: one CSV and one PNG. |
| `an_token_budget.py` | Accuracy at an equal test-token budget from existing evaluation outputs (no generation). |
| `an_token_budget_fig.py` | Figure of that table: 5-set accuracy against the answer-token budget, one line per method (needs the `pbanana` Python). |
| `hf_sync.py` | Backs up the public-setting runs to private Hugging Face repos and checks sizes and hashes. |
| `README.md` | This file. |

## Entry points
- Training: `train.sh NAME` -> `exp.py` -> `rlbt.sh` (methods `rlbt`, `ctrl_cont`) or the run copy
  `/hdd_data/seungpil/scratch/analysis/u_checks_0925/a176_pub_train.sh` (methods `pub_<arm>`, `stage2_grpo`;
  external veRL under `/hdd_data/seungpil/ext`). Method `cont` uses the run copy of `a225_round_coef.sh`.
- Evaluation: `scripts/launch/a266_one_set_eval.sh NAME ACTOR_OR_MODEL_DIR set...` (`PROMPT_VARIANT` required, `EVAL_K` = samples per problem).
- Waiting: `scripts/launch/a267_eval_wait.sh` queues the evaluations of each kept checkpoint in step order;
  `scripts/launch/a267_after.sh WAIT_JOB ROW PV KIND LOC` submits ROW (via `train.sh --submit`) when WAIT_JOB is done and starts its waiter;
  `scripts/launch/a268_after.sh` does the same and accepts `-` for no dependency.
- Tables: `eqstep.py`, `curve.py`, `an_token_budget.py`.
- Backup: `hf_sync.py`.

## Run a row
```
scripts/exp/train.sh NAME            # print the queue command, the base row and the pass rule
scripts/exp/train.sh NAME --dry      # PRINT_CMD=1 dry run: lineages and both stage commands; no GPU, nothing written
scripts/exp/train.sh NAME --submit   # submit to the GPU queue (priority = prio column)
```
Before `--submit` (docs/INTENT.md §7-1): look for the knob in `docs/TRIED_AXES_1205.md` and the ledger, write the hypothesis
and pass rule, compare `--dry` with the base row's `--dry` (every differing token is the one change), and read the step-1 and
step-10 metrics against the base row. Step metrics: RLBT rows in `logs/queue_<NAME>.log` (`[MC][PFX] step=` lines);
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

Old launchers are in `scripts/launch/` and `archive/`; new experiments do not add launchers.
