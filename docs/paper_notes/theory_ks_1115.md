# Keep/search decomposition of continuations (11-15)

Script: /hdd_data/seungpil/scratch/analysis/u_checks_0925/a220_keep_search.py (CPU, reads pfx_rollouts.jsonl).
Runs: RLBT = dapoHb0w20(+d), control GRPO (continuation) = dapoHc0w20(+d), seed 3, same problems per step.
keep = last box of the continuation equals the first answer; s = accuracy when the answer changed; q = accuracy.
Training rollouts on the weighted training set (not held-out), 22-39 groups per two steps, string match.

| steps | RLBT wrong-first keep / s / q | CTRL wrong-first keep / s / q | RLBT correct-first keep / q | CTRL correct-first keep / q |
|---|---|---|---|---|
| 1-2   | .52 / .30 / .14 | .51 / .27 / .13 | .71 / .89 | .72 / .89 |
| 9-10  | .28 / .85 / .50 | .47 / .65 / .27 | .64 / .88 | .60 / .90 |
| 19-20 | .37 / .78 / .51 | .63 / .44 / .16 | .72 / .88 | .76 / .92 |
| 59-60 | .21 / .84 / .65 | .47 / .77 / .37 | .76 / .89 | .64 / .995 |
| 95-100| .19 / .85 / .67 | (not computed)  | .70 / .74 | (not computed) |

Wrong-first groups with no correct continuation (no GRPO signal): steps 1-2 55% (RLBT) / 58% (CTRL); steps 59-60 8% / 36%.
Correct-first rows whose answer changed: RLBT about 10% at steps 59-60, CTRL about 0.5%.
