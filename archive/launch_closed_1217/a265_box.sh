#!/bin/bash
# a265 (12-12) D3, GPU part: commit-weight box scores (the recipe's cut rule input) for part I of N of a265_pfx.py's texts file.
#   = the a224/a234_prep.sh call: mc.shift_check --boxes --only_selected --pool_texts <texts> --model_path <base 4B> --out_dir <dir>, resumable via DONE.
#   Part I = lines with (line number - 1) % N == I (one first attempt per problem, so one box row per uid per part).
#   CPU estimate (--dry_run on the 4,769-problem partial): 162 GPU-min -> about 7 GPU-h for ~12,300 problems, i.e. ~1.8 h per part with N=4.
# usage: bash a265_box.sh WORK_DIR I N      (WORK_DIR = /hdd_data/seungpil/scratch/data/mc_pfx_dapoall_u1_work, written by a265_pfx.py --texts_only)
# then : a265_pfx.py --cut commit --box_scores WORK_DIR/box_*of<N>/box_scores.jsonl
set -euo pipefail
W=${1:?WORK_DIR}; I=${2:?I}; N=${3:?N}
cd /home/ubuntu/seungpil/metacognition-math
export PROMPT_VARIANT=plain HF_HOME=/hdd_data/seungpil/scratch/hf_home HF_DATASETS_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 TMPDIR=/hdd_data/seungpil/tmp
PY=/hdd_data/seungpil/envs/verl09/bin/python; O=$W/box_${I}of$N; P=$W/u1.texts.part${I}of$N.jsonl
[ -s $W/u1.texts.jsonl ] || { echo "[a265-box] no texts: $W/u1.texts.jsonl" >&2; exit 3; }
[ -e $O/DONE ] && { echo "[a265-box] part $I/$N already done"; exit 0; }
awk -v i=$I -v n=$N '(NR - 1) % n == i' $W/u1.texts.jsonl > $P
mkdir -p $O
$PY -m mc.shift_check --boxes --only_selected --pool_texts $P --model_path /hdd_data/seungpil/scratch/models/Qwen3-4B-Instruct-2507 --out_dir $O ${BOX_DRY:+--dry_run}
[ -n "${BOX_DRY:-}" ] || touch $O/DONE
