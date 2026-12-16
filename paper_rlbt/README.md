# paper_rlbt — code behind "The Blindfolded Teacher" (RLBT), by paper section

One folder per paper section, so each section's code can be read (and later shrunk) in one place.
Built 2026-11-09 from the working folders; **nothing was moved, and no logic was changed**.

* Every script here is the one that produced the paper result and keeps its original file name (line 1 or 2 names the original).
* Paths come from `configs/paths.yaml` through `env.sh`: run `source paper_rlbt/env.sh` first, also before a python script.
  Outputs can be redirected with `RLBT_OUT` (file) / `RLBT_OUT_DIR` (folder) / `RLBT_CACHE`.
* The results in the manuscript of 2026-12-16 come from the old setting (893 problems, up to 100 steps). The 200-step runs need these scripts again.
* The method itself is **not copied**: `$RLBT_REPO/mc/` (python package, 5,000-line budget; entry `mc/run.sh` → `mc.trainer`).
* Figure code stays in the paper repo (`paper/`, its own git repo synced to Overleaf); `figures/` holds symlinks to `paper/figures/*.py`.
* Large data stays outside the repo and is reached through `env.sh`. The folder holds only small scripts and docs.

## Use

```bash
source paper_rlbt/env.sh        # optional: every script here sources it itself; export RLBT_* first to override a path
bash paper_rlbt/tests/run_all.sh   # all checks (CPU only, output under <tmp>/paper_rlbt_test)
```
GPU jobs go through the queue as before (`$RLBT_ENV_SIMPLERL/bin/python $RLBT_REPO/scripts/local/gpu_queue.py submit --name <job> --cmd '<command>'`).
The commands below are the queue commands of the paper runs, with the launcher path replaced by the copy.

## Tree (files per folder)

| folder | files | content |
|---|---|---|
| `env.sh` | 1 | all paths (scratch, data, eval, models, checkpoints, logs, queue, vendored baseline repo, envs verl09/simplerl/sdanalysis, section folders) |
| `s3_method/` | 2 | `a78w_ablate.sh` — the RLBT-family launcher (RLBT, GRPO first-attempt continuation, teacher-context and other ablations) → `mc/run.sh SPONT_PFX`; `a203_ablate.sh` = a78w + `TR_DATA` (training parquet) + a guard that refuses to reuse a finished stage trained on other data/weights (defaults = a78w's commands) |
| `s4_setup/data/` | 13 | first-attempt pool, cut + weights, hedge routing (1,190 rows / 893 problems), public-baseline parquet, Pair-SFT pairs, hdev; `a205_pweight.py` = problem-uniform weights for the 20k setting; `a202_data2820.py` = broad set (2,809 DAPO problems, one first attempt each, test/dev overlap filter, uniform weights) |
| `s4_setup/eval/` | 8 | contests (AIME24/25, HMMT25, avg@16), hdev + 2026 contests (step choice), MATH-500 / MATH L5 / MMLU-Pro, base model |
| `s4_1_main/baselines/` | 2 (+6 configs, +pair_sft 2, +opsd README) | `a176_pub_train.sh` — the one public-baseline launcher (GRPO, SDPO(-EMA), RLSD(-paper), RLRT), reward, Pair-SFT, empty OPSD slot |
| `s4_1_main/compute/` | 6 | FLOPs (exact and 2N/6N), GPU-hours, pass@k at equal test tokens, test tokens |
| `s4_2_analysis/` | 17 | teacher-context intervals, escape test, PMI / entropy maps, entropy-bonus GRPO, length control + forced "Wait", equal-budget re-grade |
| `s4_3_behavior/` | 12 | word counts, behaviour rows, token example (shade + top-k), fork shift, attention, answer / semantic diversity |
| `appendix/` | 6 (+sizes 10, dev_stage 1, rep 5) | decline, dev-stage tables, Gandhi habits, 1.7B/8B data + evals, repeated-row analysis |
| `figures/` | 18 symlinks | `paper/figures/*.py` (figs_1106.py draws every body/appendix figure except fig1_overview = figs_overview1102.py) |
| `tests/` | 8 | `run_all.sh` and the checks it runs |

## Launchers

### RLBT family — `s3_method/a78w_ablate.sh`
Two stages in one call: stage A = 10 steps, teacher weight 1 (lineage `…_dapoH<VTAG>_r7168b32`); stage B continues from A's step 10 with
teacher weight `COEF_B` (.25) up to `LSTEPS` (lineage `…_dapoH<VTAG>d_r7168b32`); kept actors → `$RLBT_CKPT/keep_hedge/<VNAME>_s<SEED>_step<N>`.
a78w = a78v = a78u = a78r (= a78p with COEF_B) when its extra knobs (WKEY, BW, REPC, LRV, ROLLN, TRUNC) are unset; `tests/test_rlbt_dryrun.sh`
shows the lineages and the exact `mc.trainer` commands are identical to those of the original launcher of every run below, and that the
config equals the `RUN_ENV.txt` stored in the real checkpoint.

Common prefix of every command: `cd $RLBT_REPO && TMPDIR=$RLBT_TMP TCTX=blind SEED=3 CUT_MAX=999 JOBNAME=<job>` and suffix `bash $RLBT_S3/a78w_ablate.sh`.

| paper use | job (original launcher) | extra env |
|---|---|---|
| RLBT, Table main (step 20), curves to 100 | `rl_TdecayB0_s3_L40` (a78r) then `_L100` (a78u, same lineage) | `LSTEPS=100 VNAME=TdecayB0 VTAG=b0 VX="PFX_GUARD_ABS=9 PFX_TRUNC_R=0"` |
| GRPO (first-attempt continuation) = RLBT without teacher | `rl_Ctrl0_s3_L20` / `_L100` (a78r) | `LSTEPS=100 VNAME=Ctrl0 VTAG=c0 VX="PFX_GUARD_ABS=9 PFX_TRUNC_R=0 PFX_DISTILL=0 PFX_OPSD_K=0 PFX_TEACHER_CTX="` |
| Table ctx: teacher sees first attempt | `rl_TdecayS0_s3_L20` (a78r) | `TCTX=same LSTEPS=20 VNAME=TdecayS0 VTAG=s0 VX="PFX_GUARD_ABS=9 PFX_TRUNC_R=0"` |
| Table ctx: gold answer, first attempt hidden | `rl_TdecayEB0_s3_L20` (a78r) | `LSTEPS=20 VNAME=TdecayEB0 VTAG=eb0 BN=$'\n\nNote: The correct final answer is {G}. Solve the problem and show the work.' VX=<as RLBT>` |
| §4.2 reverse-KL RLBT; tab:p3 | `rl_TdecayB0rv_s3_L20` / `_L100` (a78v) | `LSTEPS=100 VNAME=TdecayB0rv VTAG=b0rv VX="PFX_GUARD_ABS=9 PFX_TRUNC_R=0 PFX_OPSD_DIR=rev"` |
| tab:map: cut masked | `rl_TdecayB0mask_s3_L60` (a78w) | `TRUNC=mask LSTEPS=60 VNAME=TdecayB0mask VTAG=b0 VX=<as RLBT>` |
| tab:map: uniform sampling (running) | `rl_TdecayB0U_s3_L40` (a78w) | `WKEY=uniform_none LSTEPS=40 VNAME=TdecayB0U VTAG=b0u VX=<as RLBT>` |
| decline: uniform + 16k cap (running) | `rl_TdecayB0U16_s3_L40` (a78w) | `WKEY=uniform_none RL_PFX=16384 LSTEPS=40 VNAME=TdecayB0U16 VTAG=b0u16 VX="<as RLBT> MC_LEAN_LOGITS=1 MC_ENT_CHUNK=1"` |
| **20k unified setting (11-10, queued after the U16 decision)**: RLBT | `rl_TdecayB0P20_s3_L100` (a203) | `TR_DATA=$RLBT_DATA/mc_pfx_hedge_route_pw.parquet WKEY=pweight RL_PFX=20480 LSTEPS=100 TCTX=blind VNAME=TdecayB0P20 VTAG=b0p20 VX="PFX_GUARD_ABS=9 PFX_TRUNC_R=0 MC_LEAN_LOGITS=1 MC_ENT_CHUNK=1"` |
| 20k: GRPO (continuation) | `rl_Ctrl0P20_s3_L100` (a203) | as above + Ctrl0 VX (`PFX_DISTILL=0 PFX_OPSD_K=0 PFX_TEACHER_CTX=`), VNAME Ctrl0P20, VTAG c0p20 |
| decline: broad data, 7k / 16k (running) | `rl_TdecayB0D28_s3_L100`, `rl_TdecayB0D28L16_s3_L100` (a202 = a203 without the guard) | `TR_DATA=$RLBT_DATA/mc_pfx_dapo2820.parquet WKEY=uniform_none LSTEPS=100 VNAME=TdecayB0D28 VTAG=b0d28` (16k: `+ RL_PFX=16384`, VX adds `MC_LEAN_LOGITS=1 MC_ENT_CHUNK=1`, VTAG b0d28l16) |
| decline: GRPO first-attempt, broad data (running) | `rl_Ctrl0D28_s3_L100` (a202) | as above + Ctrl0 VX, VTAG c0d28 |
| dev stage, earlier version (−0.5 on a cut) | `rl_TdecayB_s3_L100` (a78p), `rl_TdecayBnoD_s3_L100` (a78r, `COEF_B=1`), `rl_TdecayBU_s3_L100` (a78u, `WKEY=uniform_none`) | `VX="PFX_GUARD_ABS=9"`, VTAG b / bn / bu |
| §4.2 entropy-bonus GRPO; tab:p3 | `rl_Ctrl0ent{1,3,10,30,100}_s3_L20` | `ENT_COEF=0.001…0.1 MC_LEAN_LOGITS=1` + Ctrl0 env, launcher `$RLBT_S42/a184_ctrl0ent.sh` (a78r + `a184_run_ent.sh` = mc/run.sh + entropy bonus) |
| dev stage GRPO first-attempt (hedgeC) | `rl_hedgeC_s3_L100` | `SEED=3 LSTEPS=100 bash $RLBT_APPENDIX/dev_stage/a78q2_hedgeC_long.sh` |

### Public baselines — `s4_1_main/baselines/a176_pub_train.sh`
Vendored repo `$RLBT_SD` (beanie00/self-distillation-analysis, veRL 0.7.0.dev), env `$RLBT_ENV_SDANALYSIS`, reward `a130_reward.py` (our grader).
a176 = a153 = a141 = a130 when `PUB_DATA LPFX KEEP_STEPS N_GPUS RLRT_EPS PUB_THINK RESP_LEN` are unset. `PRINT_CMD=1` prints the trainer command and exits.
`tests/test_baselines_printcmd.sh`: identical to the original launcher for all 11 runs below, except `custom_reward_function.path` (now inside paper_rlbt).
`configs/*.yaml` are reference copies of the vendored configs the launcher reads (`--config-name`; `rlsd_paper.yaml` is our addition) — run_all checks they are identical.

| paper use | job (original) | command (`cd $RLBT_UCHK` not needed) |
|---|---|---|
| Table main 4B: GRPO (full solution), RLRT, RLSD, SDPO | `pub_{grpo,rlrt,rlsd_paper,sdpo_ema}_s3` (a130) | `STEPS=100 ARM=<arm> SEED=3 bash $RLBT_BASELINES/a176_pub_train.sh` |
| Table main 1.7B column (non-thinking; GRPO .178, RLRT .257 at step 100) | `pm893_q17_{grpo,rlrt,sdpo_ema}_s3` (a153) | `STEPS=100 MODEL_PATH=$RLBT_MODELS/Qwen3-1.7B PUB_DATA=$RLBT_DATA/pm893/q17/pm893_q17_pub_train.parquet LPFX=pm893_q17_ KEEP_STEPS='20 40 60 100' RLRT_EPS=0.5 ARM=<arm> SEED=3 bash …/a176_pub_train.sh` |
| 1.7B thinking mode (running / pending, will replace the column) | `pm893_q17k_{grpo,rlrt,rlsd_paper,sdpo_ema}_s3` (a176) | as above with `pm893/q17k/pm893_q17k_pub_train.parquet LPFX=pm893_q17k_ PUB_THINK=true RESP_LEN=24576` |
| **20k unified setting (11-10, queued after the U16 decision)**: Table main 4B GRPO (full solution), RLRT (lambda .5 -> 0 over 30 steps), RLSD, SDPO | `r20k_{grpo,rlrt,rlsd_paper,sdpo_ema}_s3` (a176) | `STEPS=100 LPFX=r20k_ RESP_LEN=20480 ARM=<arm> SEED=3 bash $RLBT_BASELINES/a176_pub_train.sh` |
| Pair-SFT (Table main, escape, devpair) | `pairshr_s3` | `SEED=3 bash $RLBT_PAIR_SFT/a134_pair_shared.sh` (data a134_pair_shared_data.py → a84_sft_train.py → contest eval) |

### Evals — `s4_setup/eval/`
All: T .7, top-p .8, top-k 20, 38,912 tokens, seed 11, PROMPT_VARIANT=plain, graded by `mc.eval` (summary.json `acc`). Output `$RLBT_EVAL/f_<NAME>_<bench>/`.
`bash a117_full_eval.sh NAME ACTOR_DIR` (AIME24/25, HMMT25, k16; → a117c → a79_gen_multi) · `a157_sel_eval.sh NAME ACTOR` (hdev k4 = step choice, AIME26/HMMT26 k16) ·
`a120_ext_eval.sh` (MATH-500, MATH L5, MMLU-Pro, hdev k4) · `a154_eval2026.sh` (2026 contests) · `a79_rlrt_eval.sh base=$RLBT_MODELS/Qwen3-4B-Instruct-2507` (before training → `eval/rl_base_*`).
Names: RLBT `TdecayB0_s3_step20` from `$RLBT_CKPT/keep_hedge/TdecayB0_s3_step20/actor`; public `pub_<arm>_s3_step<N>` from `$RLBT_CKPT/pub/<arm>_s3/global_step_<N>/actor`.

## MANIFEST — paper item → code

`F=$RLBT_FIGDATA` (paper/figures/data_1105), `P=$RLBT_PAPER_FIG`, `E=$RLBT_EVAL`, `B=$RLBT_UCHK/best_step_1105`; py = `$RLBT_ENV_VERL09/bin/python`.
"hand" = numbers typed from the listed data (no table script). Figures: `cd $RLBT_DIR/figures && python3 figs_1106.py en <fig>` (writes into paper/figures — use `tests/test_figure.py` for a scratch render).

### Section 3 (method) and Section 1
| item | script(s) | command / inputs | output |
|---|---|---|---|
| fig:overview (`fig1_overview`) | figures/figs_overview1102.py | `python3 figs_overview1102.py`; reads `P/data_shade_rows.json` (s4_3 a135, default run = earlier −0.5 RLBT), `F/flops_exact.json`, `E/{rl_base,f_TdecayB0_s3_step20}_aime24/texts.jsonl` | `P/{en,ko}/fig1_overview.pdf` |
| fig:shade | figures/figs_1106.py `fig_shade` ← s4_3_behavior/a135_shade_rows.py | `A135_RUN=$RLBT_MODELS/merged_TdecayB0_s3_step20_step20 A135_RUN_EVAL=f_TdecayB0_s3_step20 A135_OUT=P/data_shade_rows_b0.json py a135_shade_rows.py` (GPU) | `P/data_shade_rows_b0.json` |
| RLBT training | s3_method/a78w_ablate.sh → mc/run.sh | see Launchers | checkpoints, logs |

### Section 4 setup
| item | script(s) | command / inputs | output |
|---|---|---|---|
| 4B first-attempt pool + cut + weights | s4_setup/data/a77_dapo.sh (pool/prep/screen/gate per chunk h=0..11) → a77_dapo.py, a75_model2.py, a56_hard_class.py, a53_hard_dev.py, `mc.pool`, `mc.shift_check`, `mc.probe` | `bash a77_dapo.sh pool <h>` … `gate` (GPU) | `$RLBT_DATA/mc_pfx_commit_dapo_screen_plain_le6000.parquet` |
| long first attempts (≤ 9,000 tokens) + route column | a109_long_data.py (uses a75_model2, a107_route_data) | `py a109_long_data.py` | `…_long9000_route.parquet` (5,757 rows / 1,962 problems) |
| training rows (1,190 rows / 893 problems, hedge balance) | a117_hedge_data.py | `py a117_hedge_data.py` | `$RLBT_DATA/mc_pfx_hedge_route.parquet` |
| public-baseline data (893 problems) | a130_build_data.py | `py a130_build_data.py` | `$RLBT_DATA/pub_train_hedgeprobs.parquet` |
| Pair-SFT pairs | a134_pair_shared_data.py (+ a84_sft_data.py) | run by pair_sft/a134_pair_shared.sh (`--seed 301`) | `$RLBT_CKPT/pairshr_s3/data.jsonl` |
| hdev (326 problems, step choice) | a53_hard_dev.py | `build` / `select` / `build 2` / `select … 2` / `merge` | `$RLBT_DATA/hdev_all.parquet` |
| evals | s4_setup/eval/* | see Evals | `E/f_*`, `E/rl_base_*` |

### Section 4.1 (main)
| item | script(s) | command / inputs | output |
|---|---|---|---|
| tab:main 4B (hand) | evals above | `E/<run>_{aime24,aime25,hmmt25,aime26,hmmt26,math500}/summary.json` `acc`; runs: `rl_base` (2026: `f_base_q4_*`), `f_pairshr_s3_step92`, `f_pub_grpo_s3_step100`, `f_Ctrl0_s3_step100`, `f_pub_rlsd_paper_s3_step100`, `f_pub_sdpo_ema_s3_step20`, `f_pub_rlrt_s3_step60`, `f_TdecayB0_s3_step20`; step = best `f_*_hdev` | — |
| tab:main 1.7B / 8B (hand) | appendix/sizes/a140_base_eval.sh, a141_base_eval.sh, a153_eval.sh | `E/f_q17_base_*` (.076), `E/f_q8_base_*` (.201), `E/f_pub_pm893_q17_{grpo,rlrt}_s3_step100_*` (.178/.257) | — |
| fig:converge (a), fig:steps, fig:gpuh | s4_1_main/compute/a197_flops_exact.py (imports a180_flops.py) | `py a197_flops_exact.py`; training logs `$RLBT_LOGS`, eval summaries | `F/flops_exact.json` (a180 → `F/flops.json`: GPU-hours, 2N/6N) |
| fig:converge (b) | a198_passk_summary_grader.py, then a198c_passk_add.py (adds SDPO, Pair-SFT) | `py a198_…py; py a198c_…py` (a198c writes `passk_tok_a198c.json`, renamed by hand) | `F/passk_tok.json` |
| tab:flops (RLBT 3.53e18), fig:traincost caption (39%) | a197_flops_exact.py (+ a131_flops.py for the shared selection pool 1.208e18 and the offline pipelines) | `py a197_flops_exact.py`; RLBT row = B0 step-20 `cum_flops` + `prep.total.dense` + a131 `selection_pool` (11-09) | `P/data_1105/flops_exact.json`, `P/data_flops.json` |
| fig:cost caption numbers | a180_flops.py (`gpu_hours`), a188_testtok.py | `py a188_testtok.py` | `F/flops.json`, `F/test_tokens.json` |

### Section 4.2 (what drives the gain)
| item | script(s) | command / inputs | output |
|---|---|---|---|
| tab:ctx accuracies (hand) + intervals | runs via s3_method (S0, EB0, Ctrl0, B0); s4_2_analysis/pairctx.py, pairc0.py (exec pair2.py: paired problem bootstrap, 4000 draws, seed 0) | `cd s4_2_analysis && python3 pairctx.py` / `pairc0.py` (verl09 for `mc.eval`) | printed (ledger RESULTS_cd9.md l.3061) |
| tab:escape | s4_2_analysis/a133_inject_wrong.py (GPU, k=4, 149 wrong + 118 right first attempts) → esc.py | `py a133_inject_wrong.py <run> --max 32768 --mml 49152` for `rl_base f_Ctrl0_s3_step20 f_pairshr_s3_step92 f_pub_rlrt_s3_step20 f_TdecayB0_s3_step20`; `python3 esc.py $E/a133_inject_m32768/<run>.jsonl` | printed (l.3016/3055); a180_escape_ci.py → `F/escape_ci.json` (fix with CIs) |
| "telling the model its answer is wrong" | a177_inject.py (`--note`, `--fewshot`) | as a133, folders `_gen`, `_fs` | `E/a133_inject_m32768_{gen,fs}/` |
| fig:pmi, fig:shadeba, fig:example (c) | s4_2_analysis/a132_pmi_map.py (GPU) | `A132_TEXTS=rl_base py a132_pmi_map.py <run>` for `f_TdecayB0_s3_step20 f_pub_rlrt_s3_step60 f_Ctrl0_s3_step100 f_TdecayS0_s3_step20 f_pub_grpo_s3_step100` | `E/a132_pmi/<run>__on_rl_base.npz` |
| pre-answer entropy (§4.3 text) | a189_preH.py | `py a189_preH.py` (the 5 npz) | `F/pre_answer_entropy.json` |
| fig:entropy (b) | entropy_extract.py (orig best_step_1105/) | `python3 entropy_extract.py B/fade_copy.json B/entropy_curves_best.json` | `B/entropy_curves_best.json` |
| fig:entropy (a) | **untraced** (`F/fade.json`: KL/entropy per step from training logs; no script on disk) | — | `F/fade.json` |
| entropy-bonus GRPO, reverse-KL RLBT (hand; tab:p3) | a184_ctrl0ent.sh + a184_run_ent.sh; s3_method (rv) | see Launchers; `E/*/summary.json` | — |
| fig:length | a146_lencontrol.py; a136_budget_force.{sh,py} (forced "Wait", GPU); a146b_forced_line.py | `A146_OUT=B/data_lencontrol_best.json A146_RUNS="rl_base f_pairshr_s3_step92 f_pub_grpo_s3_step100 f_hedgeC_s3_step100 f_pub_rlsd_paper_s3_step100 f_pub_sdpo_ema_s3_step20 f_pub_rlrt_s3_step60 f_TdecayB0_s3_step20 f_TdecayB0_s3_step40 f_bforce_base" py a146_lencontrol.py`; forced evals `NAME=f_bforce_pub_grpo_s3_step100 MIN_TOK=20000 MAX_WAITS=20 bash a136_budget_force.sh --model_path <merged>`; `A146_CTRL=f_bforce_pub_{grpo_s3_step100,rlrt_s3_step60} A146_OUT=B/data_lencontrol_forced_{grpo,rlrt}.json py a146b_forced_line.py` | `B/data_lencontrol_*.json` |
| fig:budget, tab:regrade | a197_budget_regrade.py | `py a197_budget_regrade.py` | `F/budget_regrade.json` |

### Section 4.3 (behaviour)
| item | script(s) | command / inputs | output |
|---|---|---|---|
| fig:behavior, tab:behavior | a139_behaviour.py + words_best.py → make_tables.py; a180_ctrl0_row.py (GRPO first-attempt at 100) | `A139_RUNS="<9 runs of B/data_behaviour_best.json>" A139_REF=f_TdecayB0_s3_step20 A139_OUT=B/data_behaviour_best.json py a139_behaviour.py`; `python3 words_best.py B/data_words_best.json`; `py make_tables.py`; `py a180_ctrl0_row.py` | `B/best_step_1105.json`, `F/behaviour_ctrl0_100.json`; the other rows are typed into `figs_1106.BEH` (hand) |
| fig:example (a,b) | a135_shade_rows.py, a174_topk.py | `A135_PIDS=aime24:4 A135_RUN=$RLBT_MODELS/merged_TdecayB0_s3_step20_step20 A135_RUN_EVAL=f_TdecayB0_s3_step20 A135_OUT=$RLBT_UCHK/data_shade_fig10.json py a135_shade_rows.py --win 600`; `A174_K=4 py a174_topk.py --win 600` | `$RLBT_UCHK/data_shade_fig10.json`, `data_topk_aime24_4.json` |
| "reopening words gain .25 at the fork" | a185_fork.py; a180_example.py (teacher by class) | `py a185_fork.py` (GPU); `py a180_example.py` | `F/fork_shift.json`, `F/teacher_by_class.json`, `F/example_escape.json` |
| fig:attn | a186_attn.py (imports a178_attn.py) | `py a186_attn.py` (GPU) | `F/attn.json` |
| distinct final answers | a180_diversity.py | `py a180_diversity.py` | `F/diversity.json` |
| semantic diversity (\todo) | a193_semdiv.py | `py a193_semdiv.py` | `F/semantic_diversity.json` (not yet produced) |

### Appendix
| item | script(s) | command / inputs | output |
|---|---|---|---|
| fig:decline | appendix/decline_data.py (= `P/data_decline_1105.py`) then a198b_decline_fill.py | `py decline_data.py` (→ decline_1105/decline.json, copied to F by hand); `py a198b_decline_fill.py` | `F/decline.json` |
| tab:main20 (hand + intervals) | s4_2_analysis/pair2.py, pairc0.py | step-20 `summary.json`; `python3 pair2.py` | printed (l.3001/3033) |
| tab:regrade, fig:budget | s4_2_analysis/a197_budget_regrade.py | above | `F/budget_regrade.json` |
| tab:caps | s4_2_analysis/a146_lencontrol.py (defaults: earlier TdecayB runs) | `py a146_lencontrol.py` | `P/data_lencontrol_1101.json` |
| tab:devpair (hand) | s4_setup/eval (a117, a120, a154) | `E/{rl_base,f_pairshr_s3_step92}_*/summary.json` | — |
| tab:rep, tab:repvisit, tab:repwindow | appendix/rep/{load,an,an2,an3,an4}.py (run from that folder; an4 reads `rec_*.pkl` from cwd) | rollouts `$RLBT_CKPT/mc_SPONT_PFX_…_dapoHb{,d}_r7168b32/pfx_rollouts.jsonl`, `…_dapoHL_…` | printed (docs/paper_notes/repeat_rows_1101.md) |
| tab:vote | s4_3_behavior/a139_behaviour.py → appendix/a139_tables.py | `P/data_behaviour_1030.json` (`pooled.maj`) | — |
| tab:seeds (hand) | dev-stage runs (a78d/a78i, not copied) | `E/{f_hedgeC_s3_step20,f_hedgeC_s5_step20,f_Tdecay_s3_step20,f_TdecayX_s5_step20,f_TdecayB_s3_step20}_*/summary.json`; bootstrap from `P/data_behaviour_1030.json` | — |
| tab:inject | s4_2_analysis/a133_inject_wrong.py (8k), appendix/a125_behavior_pack.py (+a121) | `py a125_behavior_pack.py … --out P/data_behavior.json` | `P/data_behavior.json`, `E/a133_inject/` |
| tab:token, fig:shade | s4_3_behavior/a135_shade_rows.py | see fig:shade | `P/data_shade_rows_b0.json` (`summary`) |
| fig:shadeba, fig:attn | see §4.2 / §4.3 | | |
| tab:p3 (hand) | runs: s3_method (rv), s4_2_analysis/a184_* | `E/*_s3_step{20,40}_*/summary.json` | — |
| tab:gandhi | appendix/a172_gandhi.py (Claude Message Batches; key from `/home/ubuntu/seungpil/.env`) | `python3 a172_gandhi.py submit 4; … collect` | `$RLBT_UCHK/gandhi_1105/summary_per1k.json` |
| tab:map (hand) | s4_2_analysis/pair2.py (intervals); runs in Launchers | | ledger l.2923/2929/3001 |
| tab:teachers, tab:app-teachers, tab:common, tab:values | text/config tables, read off the launchers and configs (no numbers computed) | | |
| 1.7B / 8B data | appendix/sizes/a150_clean_dapo.py → a150_pool.py → a150_gen.py (GPU) → a153_data.py select (+a152_data, a150_build) → a153_prep.sh (GPU) | `MN=q17 MODEL=$RLBT_MODELS/Qwen3-1.7B bash a153_prep.sh <G>` | `$RLBT_DATA/pm893/q17/` |
| theory (app_theory) | no code | | |

### Untraced / not reproducible from a script
1. `fig:entropy` (a): `F/fade.json` (also `ci_curve.json`, `curve_tok.json`, not used by the paper) — no producing script on disk.
2. `fig:entropy-app` caption (.26→.52, .22→.30): `P/data_entropy.json` — "parsed from queue logs", no script. Figure itself is a placeholder.
3. `fig:cost`, `fig:traincost`, `fig:example_app`, `fig:entropy-app`: placeholders (`\figplaceholder`); only caption numbers are traced (above).
4. Hand-typed tables: tab:main, tab:main20, tab:ctx, tab:devpair, tab:p3, tab:seeds, tab:map (data and runs traced; no table script).
5. tab:gandhi: the `grpo_pfx_new20` row and the bootstrap intervals were ad hoc (ledger l.3068–3069); tab:repwindow: which of an.py/an2.py prints it; the 1.7B "7%" in the tab:rep caption.
6. `eval_extra_mathl5.parquet` / `eval_extra_mmlupro.parquet` (MATH L5, MMLU-Pro, tab:devpair): made inline on 10-13, no script.
7. Dev-stage launchers for tab:seeds runs (`a78d_hedge_train.sh`, `a78i_tdecay_exact.sh`) and the 1.7B/8B thinking-mode pipeline (`a176_{chain,data,prep,train,eval,pair}*`, running) are left in `$RLBT_UCHK`, not copied.
8. `pair2.py`, `pairc0.py`, `pairctx.py`, `esc.py` came from a temporary session scratchpad (/tmp); the copies here are now their only safe home.

## Tests (`tests/`, CPU only)

`tests/run_all.sh`: every shell file parses, every python file compiles, and no code string names a folder of one machine (`no_fixed_paths.py`).
`tests/test_figure.py` redraws a figure and compares the pixels with the stored one (needs the figure data of the original server).
