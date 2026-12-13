# CODE track — adapter design for RLBT on coding (12-10, design only, no mc/ change yet)

Goal: run the math RLBT recipe unchanged (stored base first attempt → 8 continuations, cap 7,168, GRPO on the final answer +
KL to the frozen blind self) on coding rows; reward = the FINAL program passes all hidden tests. Pool + base attempts:
`scripts/launch/a263_code_pool.py` (pool `/hdd_data/seungpil/scratch/data/code_pool/`, runner = a262 sandbox).

## 1. What is math-specific today (file:function → code replacement)
| Place | Math now | Code |
| --- | --- | --- |
| first-attempt cut — `mc/pool.py: first_box_cut / pfx_commit_records` (+ `shift_check` commit weight, `probe.intermediate_box`) | end of the first committed `\boxed{}` (token end) | end of the FIRST complete ```` ```python … ``` ```` block, pushed to the token end (`_tok_end`), plus the rest of that line. Do NOT include the commit sentence after it: the math cut also stops at the box, and the continuation must choose itself between "Wait —" and "This solution…". `a263` stores `first_block_span` + `first_block_end_tok` per sample. Commit-weight filter: replace by "first block is the only/last block before EOS OR followed by test/explanation text" — no PMI commit model needed at first (one block = committed program). |
| first-attempt label — `pool.py` `first_wrong` (grade_answer of box vs gold) | answer match | first-block pass on ALL tests (`a263` `first_pass`); stored in parquet `extra_info.first_wrong` |
| prompt — `mc/context.py: VARIANTS / build_math_prompt / head_variant` | system = math rules (`plain`), user = problem | user-only turn = a262 `prompt_text` (statement + I/O line or starter code + "Write a Python solution. Put the final code in one ```python block."). New variant `code_user`: `[user: problem]` with the full text baked into `problem` |
| final answer + grade — `mc/train_hook.py: pfx_rewards` → `mc/probe.py: score(prefix, cont, gold)` | last `\boxed` of prefix+cont, `grade_answer` | LAST complete python block of prefix+cont → sandbox tests (gold = pool `pid`, tests read from `code_pool/tests/<pid>.json.gz`); `reopen` = cont has a new block, `revised` = last block ≠ first block (text), `final_correct` = pass |
| row class — `pfx_rewards` line `cls = … grade_answer(a0, ref)` | box of prefix vs label | `extra_info.first_wrong` (precomputed; no rerun) |
| repetition penalty — `train_hook: loop_char/loop_points/pfx_rep` (rlbt default `PFX_REP=0.25`) | 3rd equal `\boxed` | run with `REPC=0` first (switch exists); port later only if code loops appear (same block ≥3×) |
| teacher window start — `tctx_k` | first `\n\n` or `$` in the first 8 tokens | unchanged (`\n\n` fallback works for code) |

## 2. Unchanged (carry over as is)
Blind teacher context = `fork_head(problem, "")` + continuation (problem text only, first attempt hidden) — identical to math,
`PFX_TEACHER_CTX=blind|route|same|other`, `PFX_DISTILL`, `PFX_OPSD_K/COEF/DECAY`, `KL_COEF`, `PFX_TRUNC=zero` + `PFX_TRUNC_R`,
`PFX_BREAK_W` (uses `cls` + `final_correct` only), `PFX_CAP`, `PFX_MIX`, `PFX_RLSD`, `PFX_OPSD_GATE`, `pfx_sampler` weights
(`sample_weight` = class balance from `first_wrong`), `prefix_agent_loop`, `check_prompt_lengths`, `rlbt.sh` / `exp.py` rows.

## 3. Truncation at the cap
A continuation cut at 7,168 tokens with an unclosed block: the extractor only sees CLOSED blocks, so the final program is the
last closed block (possibly the first attempt). Use the math rule `PFX_TRUNC=zero` (cut row → `PFX_TRUNC_R`, stays in GRPO);
`newbox` = graded only if the cut row closed its own new block. No change needed beyond the scorer returning `reopen`.

## 4. Grading cost and where it runs
Call site: `populate_token_rewards` (driver, inside the patched `compute_advantage`) → `pfx_rewards` → `score` per row — synchronous,
between generation and the teacher forward; the GPUs idle while it runs. Plan: the scorer exposes `batch(pre, texts, refs)`
that grades all rows at once in a process/thread pool (a262 `run_tests`, ≤ 16 runners), and `score()` reads that cache.
Savings: (a) rows with no new block reuse the stored first-block result (zero runs); (b) identical programs deduped per problem;
(c) wrong programs stop at the first failing test. Estimate per step (256 continuations, ~40% new block, median ~20 tests,
measured 0.14 s/test incl. python start + `unshare` in the a263 dry run: 40 CodeContests tests in 5.7 s): ~100 new programs × (right: 20 tests, wrong: ~3) ≈ 1,000 test runs ≈ 150–300 CPU-s
→ **~15–30 s wall with 10–16 runners**; LCB problems with 20–40 MB test files (abc304–306 D/E etc.) dominate tails (up to 15 s
wall per test). Mitigation if needed: cap hidden tests per problem at 40 in the pool, or drop the 2% largest-test problems.
Async option (not needed at < 1 min): start grading inside `PrefixAgentLoop.run` when each row finishes, join in the hook.

## 5. Minimal change set (≤ 7 lines inside mc/)
Plug-in outside mc/: `scripts/code/code_scorer.py` (~140 lines: test cache by pid, block extraction, batch grading via a262
runner, `score(prefix, cont, ref)` with the probe keys, `first_ok(prefix, ref)`, `--selftest`), and
`scripts/code/build_code_pfx.py` (~90 lines: a263 shard outputs → RLBT parquet: rows where the problem has 1–3 of 4 first-block
passes, prefix = text[:first_block_end], `first_wrong`, `sample_weight`, `route_blind=True`, `gold=pid`, prompt variant `code_user`).
Inside mc/ (selected by env `MC_SCORER=module:obj`, unset = byte-identical math path):
1. `context.py` +1: `"code_user"` in `VARIANTS` and the user-only branch of `build_math_prompt` / `head_variant` (edit existing tuples).
2. `train_hook.pfx_rewards` +3: `sc = importlib.import_module(...)` if `MC_SCORER` else probe; `score = sc.score`; `sc.batch(pre, texts, L)` if present.
3. `train_hook.pfx_rewards` +1 (edit of the `cls` line): `first_ok = sc.first_ok` (math default `grade_answer(boxed_answer(p), ref)`).
4. `mc/run.sh` +1: lineage tag `_${MC_SCORER##*:}` when set, and pass `MC_SCORER` into `RUN_ENV`.
Total +6–7 lines → 4,999–5,000. If more room is needed, deletion candidates (closed arms, verify before deleting):
`train_hook.ds_rows/ds_span` (12 lines; pre-`PFX_TEACHER_CTX` teacher rows — all rlbt rows set TCTX), `DOUBT` + doubt branch
(~3; "teacher sees attempt" closed 10-30), `shift_check.v1p_candidates/v5_candidates/_rep` (~30) + `tests/mc/test_shift_check_v1p.py`
(99; V1′ verification axis closed 09-24), `credit.near_miss_decoy` (47; only used by shift_check v1p), `pool.pfx_screen` (21; check
`analyses.tsv` first), `DELETED_KNOBS` guard (6).

## 6. Controls on the same coding rows (existing switches only)
- Continuation GRPO without teacher: rlbt row `method=ctrl_cont` (teacher off) — same parquet.
- Teacher that sees the first attempt: `TCTX=same` (student context, no note).
- Placebo: `TCTX=other` (blind, other problem of the batch).
- Full-solution GRPO: `PFX_MIX=1` with λ→0 or a parquet with empty `prefix` (plain rows run through the same agent loop) — or
  `a176_pub_train.sh` style (needs its own code reward: not available, so use the empty-prefix mc path).
- RLRT (reference-solution-conditioned teacher): CodeContests rows have PYTHON3 reference solutions (`ref_solution` in pool;
  verify they pass our tests), LCB rows have none. So RLRT is possible on the CodeContests half only via `PFX_BLIND_NOTE`
  (`{G}` = gold) — that needs gold = reference program text, i.e. a second column; ≈ +1 line (note template reads `ref_solution`).

## 7. Open risks
Base pass rate: mixed (1–3 of 4) share decides the row count (math kept 893 / ~1,190 rows) — read `a263 --summarize`.
Revision rarity: if few base solutions write >1 block, "Wait —" continuations may mostly re-emit the same code (reward = first
attempt). Test noise: CodeContests generated tests + float/whitespace tolerance only; no special judges (multi-answer problems
dropped). Runner load on a shared box (other users' jobs): cap runners at 10–16.
