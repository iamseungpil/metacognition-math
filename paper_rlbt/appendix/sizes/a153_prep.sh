#!/bin/bash
# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a153_prep.sh (2026-11-09); only path lines differ (tests/check_copies.py).
. "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../env.sh"   # [paper_rlbt] all paths (RLBT_*)
# a153 (10-31): per-group data job (GPU) for the per-model 893-problem design: mid (all problems selected) -> box scores -> pfx cuts.
#   = a152_prep.sh with the model's OWN problems: the pool files (4 attempts per problem, std3200/gen_<tag>) are written by `a153_data.py select`, so there is no pool step here.
#   Resumable (finished steps skipped).  usage: MN=q17|q8 MODEL=/hdd_data/seungpil/scratch/models/Qwen3-8B bash a153_prep.sh G
set -euo pipefail
G=${1:?group}; MN=${MN:?MN}; M=${MODEL:?MODEL}; TG=pm893$MN
D=$RLBT_SCRATCH; P=$D/data/pm893/$MN; A=$RLBT_SIZES; PY=$RLBT_ENV_VERL09/bin/python
cd "$RLBT_REPO"
export PROMPT_VARIANT=plain HF_HOME=$D/hf_home VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 TMPDIR=$RLBT_TMP
[ -s $P/${TG}_pool_$G.summary.json ] || { echo "[a153] pool file missing: $P/${TG}_pool_$G.* (run a153_data.py select $MN)" >&2; exit 3; }
$PY $A/a153_data.py mid $MN $G
BS=$D/eval/box_scores_${TG}_$G
[ -e $BS/DONE ] || { $PY -m mc.shift_check --boxes --only_selected --pool_texts $P/${TG}_mid_$G.texts.jsonl --model_path $M --out_dir $BS && touch $BS/DONE; }
[ -s $P/${TG}_pfx_$G.summary.json ] || $PY -m mc.pool --pfx_from $P/${TG}_mid_$G.texts.jsonl --commit_scores $BS/box_scores.jsonl \
  --probe_selection $D/eval/probe_commit_selection.json --val $D/data/math_val_plain.parquet --model_path $M --out $P/${TG}_pfx_$G.parquet
echo "[a153] prep $TG group $G done"
