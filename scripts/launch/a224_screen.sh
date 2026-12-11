#!/bin/bash
# a224 (11-21): = a153_screen.sh for the round-refresh data: 8 continuations per prefix by the CURRENT policy, seed 11, 16384 tokens
#   (a153: 8192; step-20 continuations average 6-7.5k tokens vs ~3k for init), MC_PREFIX_BUDGET 17408 (prompt+prefix <= 17000). usage: bash a224_screen.sh R G
set -euo pipefail
R=${1:?round}; G=${2:?part}; TG=p893rd2; M=${MODEL:-/hdd_data/seungpil/scratch/models/merged_TdecayL30k100W20_s3_step20_step20}
D=/hdd_data/seungpil/scratch; P=$D/data/p893rd2; PY=/hdd_data/seungpil/envs/verl09/bin/python
cd /home/ubuntu/seungpil/metacognition-math
export PROMPT_VARIANT=plain HF_HOME=$D/hf_home VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 TMPDIR=/hdd_data/seungpil/tmp MC_PREFIX_BUDGET=17408
S=$P/${TG}_scr${R}_$G.sel.json; N=$($PY -c "import json;print(len(json.load(open('$S'))))")
[ "$N" != 0 ] || { echo "[a224] round $R part $G empty"; exit 0; }
[ -s $D/eval/${TG}_scr${R}_$G/summary.json ] || MC_EAGER=0 $PY -m mc.probe --model_path $M --selection $S --k 8 --max_tokens ${SCR_TOK:-16384} --seed 11 --out_dir $D/eval/${TG}_scr${R}_$G
echo "[a224] screen round $R part $G ($N rows) done"
