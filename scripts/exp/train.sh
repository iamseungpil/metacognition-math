#!/usr/bin/env bash
# train.sh NAME [--print|--dry|--submit] — run row NAME of scripts/exp/experiments.tsv (logic in exp.py; README.md explains the columns).
#   --print (default) queue command · --dry PRINT_CMD=1 dry run (no GPU, nothing written) · --submit GPU queue.
exec python3 "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/exp.py" "$@"
