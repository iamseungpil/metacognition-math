#!/usr/bin/env bash
# Check of another model size before its runs (one GPU): solve N problems once, cut them after the first answer, run two RLBT steps.
# usage: size_check.sh ROW MODEL on|off FIRST_CAP [N]      e.g. size_check.sh rl_Q17_rlbt_s3_L200 Qwen3-1.7B on 24576 253      files: <data>/std3200/check_<ROW>/
#   on  = thinking: cut after the first answer stated inside <think>       off = cut after the first box, then "Wait,"
set -euo pipefail
cd "$(dirname "$0")/../.."; . scripts/exp/paths.sh
ROW=$1 MODEL=$RLBT_MODELS/$2 THINK=$3 CAP=$4 N=${5:-253}; D=$RLBT_DATA/std3200/check_$ROW; PY=$RLBT_ENV_VERL/bin/python; mkdir -p "$D"
export PROMPT_VARIANT=base_boxed HF_HUB_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 MC_EAGER=0
if [ "$THINK" = on ]; then export MC_THINK=1; CUT=(--cut said); else CUT=(--cut first --append $'\n\nWait,'); fi
say() { echo "[size] $(date +%T) $ROW: $*"; }
[ -s "$D/pool.parquet" ] || $PY - "$RLBT_DATA/dapo_asis.parquet" "$D/pool.parquet" "$N" <<'P'
import sys, pandas as pd
p = pd.read_parquet(sys.argv[1])[["uid", "problem", "gold"]].drop_duplicates("problem").sample(int(sys.argv[3]), random_state=17).reset_index(drop=True)
p["pidx"] = range(len(p)); p.to_parquet(sys.argv[2], index=False)
P
say "first attempts"; $PY scripts/data/first_attempts.py --pv base_boxed $([ "$THINK" = on ] || echo --nothink) --model "$MODEL" --pool "$D/pool.parquet" --out_dir "$D/gen_base_boxed" --shard 0 --nshard 1 --k 1 --max_tokens "$CAP" > "$D/1_gen.log" 2>&1
say "cut"; $PY scripts/data/rlbt_rows.py --pv base_boxed --plist "$D/pool.parquet" --gen "$D/gen_base_boxed" "${CUT[@]}" --keep_all --maxp $((CAP + 2048)) --model "$MODEL" --out "$D/rows_base_boxed.parquet" > "$D/2_rows.log" 2>&1
say "two RLBT steps"; CMD=$($PY scripts/exp/exp.py "$ROW" 2>/dev/null | sed "s#TR_DATA=[^ ]*#TR_DATA=$D/rows_base_boxed.parquet SMOKE=1 TB_OVERRIDE=${SMOKE_TB:-32}#")
bash -c "$CMD" > "$D/3_train.log" 2>&1 && say "train ok" || { say "train FAILED"; grep -aE 'Error|FATAL' "$D/3_train.log" | tail -n 5 | cut -c1-300; exit 1; }
grep -aE 'step:[0-9]+ - |\[MC\]\[(PFX|OPSD)\] step' "$D/3_train.log" | sed 's/\x1b\[[0-9;]*m//g' | cut -c1-400
