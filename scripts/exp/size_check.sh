#!/usr/bin/env bash
# Check of a thinking model before its runs (one GPU, about 40 minutes for 1.7B): solve N problems, cut at the first box inside <think>, continue, two RLBT steps.
# usage: size_check.sh TAG MODEL FIRST_CAP [N]      e.g. size_check.sh q17k Qwen3-1.7B 24576 256      report: <data>/std3200/check_TAG/report.txt
set -euo pipefail
cd "$(dirname "$0")/../.."; . scripts/exp/paths.sh
TAG=$1 MODEL=$RLBT_MODELS/$2 CAP=$3 N=${4:-256}; D=$RLBT_DATA/std3200/check_$TAG; PY=$RLBT_ENV_VERL/bin/python; mkdir -p "$D"
export MC_THINK=1 PROMPT_VARIANT=base_boxed HF_HUB_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 MC_EAGER=0
say() { echo "[size] $(date +%T) $*"; }
[ -s "$D/pool.parquet" ] || $PY - "$RLBT_DATA/dapo_asis.parquet" "$D/pool.parquet" "$N" <<'P'
import sys, pandas as pd
p = pd.read_parquet(sys.argv[1])[["uid", "problem", "gold"]].drop_duplicates("problem").sample(int(sys.argv[3]), random_state=17).reset_index(drop=True)
p["pidx"] = range(len(p)); p.to_parquet(sys.argv[2], index=False)
P
say "1 first attempts"; $PY scripts/data/first_attempts.py --pv base_boxed --model "$MODEL" --pool "$D/pool.parquet" --out_dir "$D/gen_base_boxed" --shard 0 --nshard 1 --k 1 --max_tokens "$CAP" > "$D/1_gen.log" 2>&1
say "2 cut"; $PY scripts/data/rlbt_rows.py --pv base_boxed --plist "$D/pool.parquet" --gen "$D/gen_base_boxed" --cut first --keep_all --maxp $((CAP + 2048)) --model "$MODEL" --out "$D/rows_base_boxed.parquet" > "$D/2_rows.log" 2>&1
say "3 continue (8 per first attempt, at most 7,168 tokens)"; $PY -m mc.pool --pfx_screen "$D/rows_base_boxed.parquet" --out "$D/sel_all.json" > "$D/3_sel.log" 2>&1
$PY -c "import json,sys; s=json.load(open(sys.argv[1])); json.dump(s[:96],open(sys.argv[2],'w'))" "$D/sel_all.json" "$D/sel.json"
$PY -m mc.probe --model_path "$MODEL" --selection "$D/sel.json" --out_dir "$D/cont" --k 8 --max_tokens 7168 > "$D/3_cont.log" 2>&1
$PY scripts/exp/size_report.py "$D" "$MODEL" | tee "$D/report.txt"
say "4 two RLBT steps"; ROW=$($PY scripts/exp/exp.py "rl_$(echo "${TAG%k}" | tr q Q)_rlbt_s3_L200" 2>/dev/null | sed "s#TR_DATA=[^ ]*#TR_DATA=$D/rows_base_boxed.parquet SMOKE=1 TB_OVERRIDE=${SMOKE_TB:-8}#")
bash -c "$ROW" > "$D/4_train.log" 2>&1 && say "train ok" || { say "train FAILED"; grep -aE 'Error|FATAL' "$D/4_train.log" | tail -n 5; exit 1; }
