#!/bin/bash
# a153 (10-31): screening continuations (8 per prefix, T=1.0, 8192 tokens, seed 11 = a77_dapo.sh `screen`) for round R part G of the selected rows only (a153_data.py plan).
# usage: MN=q17|q8 MODEL=... bash a153_screen.sh R G
set -euo pipefail
R=${1:?round}; G=${2:?part}; MN=${MN:?MN}; M=${MODEL:?MODEL}; TG=pm893$MN
D=/hdd_data/seungpil/scratch; P=$D/data/pm893/$MN; PY=/hdd_data/seungpil/envs/verl09/bin/python
cd /home/ubuntu/seungpil/metacognition-math
export PROMPT_VARIANT=plain HF_HOME=$D/hf_home VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 TMPDIR=/hdd_data/seungpil/tmp
S=$P/${TG}_scr${R}_$G.sel.json; N=$($PY -c "import json;print(len(json.load(open('$S'))))")
[ "$N" != 0 ] || { echo "[a153] $TG round $R part $G empty"; exit 0; }
[ -s $D/eval/${TG}_scr${R}_$G/summary.json ] || MC_EAGER=0 $PY -m mc.probe --model_path $M --selection $S --k 8 --max_tokens 8192 --seed 11 --out_dir $D/eval/${TG}_scr${R}_$G
echo "[a153] screen $TG round $R part $G ($N rows) done"
