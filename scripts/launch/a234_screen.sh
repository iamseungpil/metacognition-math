#!/bin/bash
# a234 (12-03): = a224_screen.sh with TG / P / MODEL / PB from the environment (a224 hard-codes p893rd2 and MC_PREFIX_BUDGET 17408).
#   8 continuations per prefix by MODEL, seed 11, 16384 tokens; PB = MC_PREFIX_BUDGET (default 9000 = training MAX_PROMPT, data MAXP 8600).
# usage: MODEL=... TG=p893b0r P=... PB=9000 bash a234_screen.sh R G
set -euo pipefail
R=${1:?round}; G=${2:?part}; D=/hdd_data/seungpil/scratch; TG=${TG:-p893b0r}; P=${P:-$D/data/$TG}; M=${MODEL:-$D/models/merged_TdecayB0r_s3_step20_step20}
PY=/hdd_data/seungpil/envs/verl09/bin/python
cd /home/ubuntu/seungpil/metacognition-math
export PROMPT_VARIANT=plain HF_HOME=$D/hf_home VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 TMPDIR=/hdd_data/seungpil/tmp MC_PREFIX_BUDGET=${PB:-9000}
S=$P/${TG}_scr${R}_$G.sel.json; N=$($PY -c "import json;print(len(json.load(open('$S'))))")
[ "$N" != 0 ] || { echo "[a234] round $R part $G empty"; exit 0; }
[ -s $D/eval/${TG}_scr${R}_$G/summary.json ] || MC_EAGER=0 $PY -m mc.probe --model_path $M --selection $S --k 8 --max_tokens ${SCR_TOK:-16384} --seed 11 --out_dir $D/eval/${TG}_scr${R}_$G
echo "[a234] screen round $R part $G ($N rows) done"
