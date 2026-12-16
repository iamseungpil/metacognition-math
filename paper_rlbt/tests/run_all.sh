#!/usr/bin/env bash
# Cheap checks of the paper code (CPU only): every shell file parses, every python file compiles, no path of one machine is left in the code.
set -uo pipefail
. "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../env.sh"
mkdir -p "$RLBT_TEST_OUT"; rc=0
while IFS= read -r f; do bash -n "$f" || { echo "bash -n FAILED: $f"; rc=1; }; done < <(find "$RLBT_DIR" -name '*.sh' -type f)
while IFS= read -r f; do PYTHONPYCACHEPREFIX=$RLBT_TEST_OUT/pycache "$RLBT_ENV_VERL/bin/python" -W ignore -m py_compile "$f" || { echo "py_compile FAILED: $f"; rc=1; }; done < <(find "$RLBT_DIR" -name '*.py' -type f)
"$RLBT_ENV_VERL/bin/python" "$RLBT_DIR/tests/no_fixed_paths.py" "$RLBT_DIR" || rc=1
[ $rc = 0 ] && echo "paper_rlbt: all checks passed"; exit $rc
