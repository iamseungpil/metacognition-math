#!/bin/bash
# a266 (12-12) = a265_box.sh with the prompt variant: commit-weight box scores for part I of N of a266_pfx.py's texts file, PROMPT_VARIANT=PV
#   (mc.shift_check rebuilds the prompt head with that variant, so it must equal the variant of the texts). Resumable via DONE.
#   Part I = lines with (line number - 1) % N == I. Cost (a265 dry-run measure): ~2.0 GPU-s per problem -> ~9.5 GPU-h for ~17,000 problems,
#   ~1.2 h per part with N=8.
# usage: bash a266_box.sh PV I N   (WORK_DIR = /hdd_data/seungpil/scratch/data/mc_pfx_dapoasis_<PV>_work, written by a266_pfx.py --pv PV --texts_only)
# then : a266_pfx.py --pv PV --cut commit --box_scores WORK_DIR/box_*of<N>/box_scores.jsonl
set -euo pipefail
PV=${1:?PV}; I=${2:?I}; N=${3:?N}
case $PV in plain|base_boxed) ;; *) echo "[a266-box] PV must be plain|base_boxed" >&2; exit 2 ;; esac
W=${BOX_WORK:-/hdd_data/seungpil/scratch/data/mc_pfx_dapoasis_${PV}_work}   # BOX_WORK: other work dir (e.g. the .partial one for a dry test)
cd /home/ubuntu/seungpil/metacognition-math
export PROMPT_VARIANT=$PV HF_HOME=/hdd_data/seungpil/scratch/hf_home HF_DATASETS_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 TMPDIR=/hdd_data/seungpil/tmp
PY=/hdd_data/seungpil/envs/verl09/bin/python; O=$W/box_${I}of$N; P=$W/u1.texts.part${I}of$N.jsonl
[ -s $W/u1.texts.jsonl ] || { echo "[a266-box] no texts: $W/u1.texts.jsonl" >&2; exit 3; }
head -1 $W/u1.texts.jsonl | grep -q "\"prompt_variant\": \"$PV\"" || { echo "[a266-box] texts are not $PV" >&2; exit 3; }
[ -e $O/DONE ] && { echo "[a266-box] part $I/$N already done"; exit 0; }
awk -v i=$I -v n=$N '(NR - 1) % n == i' $W/u1.texts.jsonl > $P
mkdir -p $O
$PY -m mc.shift_check --boxes --only_selected --pool_texts $P --model_path /hdd_data/seungpil/scratch/models/Qwen3-4B-Instruct-2507 --out_dir $O ${BOX_DRY:+--dry_run}
[ -n "${BOX_DRY:-}" ] || touch $O/DONE
