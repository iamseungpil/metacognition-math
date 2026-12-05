# RLBT method versions and how to launch them (snapshot 2026-11-25)

Launchers here are copies of `/hdd_data/seungpil/scratch/analysis/u_checks_0925/` (the place the queue runs them from).
Trainer code is `mc/` (entry `mc/run.sh SPONT_PFX <seed> <steps>`). Ledger: `docs/RESULTS_cd9.md`. Plan and review: `tasks/todo.md`.
All runs: Qwen3-4B-Instruct-2507, data `mc_pfx_hedge_route.parquet` (1,190 stored first attempts; HF dataset `iamseungpil/metacot-cd9-data`),
32 problems x 8 continuations, LR 1e-6, eval = `a117_full_eval.sh` (AIME24/25, HMMT25) + `a157_sel_eval.sh` (hdev, AIME26, HMMT26).

Common prefix of every command:
`cd <repo> && TMPDIR=/hdd_data/seungpil/tmp SEED=3 CUT_MAX=999 TCTX=blind ... bash scripts/launch/<launcher>` submitted with
`python scripts/local/gpu_queue.py submit --name <JOBNAME> --priority N --need-mb 70000 --cmd "<command>"`.

| Version (VNAME) | Launcher | Settings that define it | Test, 5 sets (seed 3) |
|---|---|---|---|
| TdecayB0 (old best) | `a78r_tdecay_long.sh` | train cap 7,168; teacher 1.0 steps 1-10, 0.25 after; K 32; `VX="PFX_GUARD_ABS=9 PFX_TRUNC_R=0"` | 20: .563, 40: .529, 100: .486 |
| TdecayB0r (rerun of B0, 11-25) | `a78r_tdecay_long.sh` | same command as B0 + `MC_LEAN_LOGITS=1 MC_ENT_CHUNK=1` (same values, faster); `LSTEPS=20` | trained 11-26 (steps 16-20 reward .259 = B0 .258); eval waiting for a GPU |
| ToffB0r (B0r step 20, teacher off) | `a226b_b0r_off_wait.sh` -> `a225_round_coef.sh` | `COEF=0 RL_PFX=7168 MP_OVR=9000`, K 32, start = merged B0r step 20 | held (queue/held_1126); restarts the problem draw at step 1 = repeats B0r steps 1-20 problems, fix pending (docs/STATUS_1201.md) |
| TdecayL30k100W20 (main, cap 20k) | `a209_decay.sh` | `DEC=30 RL_PFX=20480`, `PFX_OPSD_K=100`, linear teacher decay 1 -> 0 | 10: .522, 20: .526, 40: .502 |
| TdecayL20k100W20 (decay 20) | `a209_decay.sh` | `DEC=20`, rest = main | 20: .535 / .526 / .531 (seeds 3/5/7) |
| TdecayL20k100W20c7 | `a209_decay.sh` | decay 20 with `RL_PFX=7168` | 10: .515 |
| ToffR2L30k100W20 / Toff3R2 (TO) | `a225_round_coef.sh` | main step 20 weights, `COEF=0`, cap 20k | global 30/40/60/80: .524/.546/.517/.536 |
| pub_r20kwA20_grpo (A) | `a176_pub_train.sh` | full-solution GRPO from main step 20 | global 30/40/60: .534/.535/.527 |
| TmixL30k100W20 (B) | `a209_decay.sh` + `PFX_MIX` | prefix kept on round(lambda*32) prompts | 20: .537 (stopped at step 45) |
| TteachCR2 (teacher refresh) | `a225_round_coef.sh` | teacher = step-20 self | rejected (length runaway) |
| Baselines pub_r20kw_{rlrt,grpo,rlsd_paper,sdpo_ema,opsd} | `a176_pub_train.sh` | published configs, cap 20,480 | RLRT 20/40/60/100: .525/.559/.562/.546 |

Exact command of the old best run (B0):
`export LSTEPS=40; TMPDIR=/hdd_data/seungpil/tmp JOBNAME=rl_TdecayB0_s3_L40 VNAME=TdecayB0 VTAG=b0 TCTX=blind SEED=3 CUT_MAX=999 VX="PFX_GUARD_ABS=9 PFX_TRUNC_R=0" bash a78r_tdecay_long.sh`

Helpers: `a220b_eval_wait.sh VNAME SEED "steps"` submits evals when a checkpoint is kept; `a227_hf_backup.py` copies data, eval outputs and merged
weights to the private HF repos (`metacot-cd9-data`, `rlbt-ckpt-archive/method_1125`). `analysis_1125/` holds the read-out scripts
(status 12-01: `docs/STATUS_1201.md`; 11-25/26 helpers a228 eval-first waiter, a229 21:00 release, a230 HF upload of B0r step 20, a231 07:00 stop) (`pt.py` scores, `diag2.py` step-to-step change with bootstrap CI, `sol.py` solution features, `sig.py` paired tests, `trend.py` training trend).
