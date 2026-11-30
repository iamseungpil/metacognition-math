# Lessons (read at session start; add one line after each user correction)

- Before scaling a method to a new model, probe the behaviour it needs (text after the first \boxed) and report mismatches at once (11-06).
- Killed queue jobs requeue: move the json out after kill (11-19).
- Never edit a running shell script; write a new file (a220b instead of editing a220) (10-xx).
- Check what the gain is made of before designing fixes: RLBT's test gain is mostly first-attempt accuracy, not fixing (11-21).
- Before naming a cause, search RESULTS_cd9.md for runs that already tested it and compare all runs' trajectories (online, B-U/U16/B0P20, Cont-GRPO, RLRT) (11-21).
- Before archiving files or killing waiters, check the ledger for prepared-not-started pipelines (a211/a212 were killed and archived by a reference scan, 11-21). Read todo + ledger before saying "not prepared".
- Never `pkill -f`/`pgrep -f` with a pattern that appears in my own command line — it kills my shell (exit 144). Find the pid with `grep "[x]pattern"` first (11-22).
- Brief numbers must be checked against code (coef 1.0 not 0.5; blind teacher sees the problem only; K=100 in main run) (11-21).
- The gain coming from first-answer accuracy is the intent and what the paper says; do not report it as a tension or caveat (11-23).
- Say "exists" only after opening the contents: a folder name or a symlink is not a checkpoint; the token may be in the parent .env (11-25).
- Before averaging "the same setting" runs, read each lineage name: group by train cap / K / schedule first (the 9 "old-setting" runs had 4 different caps) (11-25).
- One checkpoint moves ±1.5 pts on the 5 test sets: call a rise or a fall only when two or more points agree (11-25).
- Upload the best run's weights to HF before any cleanup, and write every deletion in the ledger (B0 step 20 was lost) (11-25).
- Asking for OK and then acting before the answer is a violation; a question from the user is not an approval (11-24).
- When the user gives a constraint ("only GPU 7 tonight"), do not add automation that stops running jobs on my own; ask or leave it (11-25).
