#!/usr/bin/env bash
# eval.sh NAME ACTOR_OR_MODEL_DIR set...
# Single eval entry point. Runs the verified a232b one-set eval (sets: aime24 aime25 hmmt25 aime26 hmmt26 hdev).
# NAME must end in _step<N>. Output: /hdd_data/seungpil/scratch/eval/f_<NAME>_<set>/{texts.jsonl,summary.json}
exec bash "${RLBT_RUNCOPY:-/hdd_data/seungpil/scratch/analysis/u_checks_0925}/a232b_one_set_eval.sh" "$@"
