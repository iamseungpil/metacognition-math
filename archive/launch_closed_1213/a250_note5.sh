#!/bin/bash
# a250 (12-05) oracle note on the 5 test sets, base model (Sec. 4.2 'noticing errors'; 5-set version of a133 --note oracle).
# Same stored first attempts as a241 / anchor_b4 (a238 wrong_0/right_0 + a239 wrong_new/right_new); a TRUE note is appended after the
# prefix (a133 wording: "\n\n(Note: my answer above is incorrect.)\n" on wrong rows, "... is correct.)\n" on right rows).
# Sampler as a241 (mc/probe.py --selection: k=8, T=1.0, cap 20,480, seed 11). Compare recover/keep with anchor_b4 b/c (no note).
# usage: bash a250_note5.sh  -> eval/note5_base/{wrong_67,wrong_new,right_67,right_new}/ + summary.json (a241_recover.py)
set -uo pipefail
cd /home/ubuntu/seungpil/metacognition-math
export PROMPT_VARIANT=plain MC_THINK=0 HF_HOME=/hdd_data/seungpil/scratch/hf_home HF_DATASETS_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 MC_EAGER=0 TMPDIR=/hdd_data/seungpil/tmp
PY=/hdd_data/seungpil/envs/verl09/bin/python; D=/hdd_data/seungpil/scratch; O=$D/eval/note5_base; M=$D/models/Qwen3-4B-Instruct-2507
mkdir -p $O/sel $TMPDIR
for p in anchor_b4_test/sel/wrong_0:wrong_67 anchor_b4_all/sel/wrong_new:wrong_new anchor_b4_test/sel/right_0:right_67 anchor_b4_all/sel/right_new:right_new; do
  s=${p%%:*}; t=${p##*:}
  $PY - "$D/eval/$s.json" "$O/sel/$t.json" <<'EOF'
import json, sys
rows = json.load(open(sys.argv[1]))
for r in rows:
    ok = str(r["first_correct"]) == "True"
    r["prefix"] += "\n\n(Note: my answer above is correct.)\n" if ok else "\n\n(Note: my answer above is incorrect.)\n"
json.dump(rows, open(sys.argv[2], "w"), ensure_ascii=False); print(sys.argv[2], len(rows))
EOF
  [ "${DRY:-0}" = 1 ] && continue
  [ -s $O/$t/texts.jsonl ] && { echo "[a250_note5] $t already done"; continue; }
  $PY -m mc.probe --model_path $M --selection $O/sel/$t.json --out_dir $O/$t --k 8 --max_tokens 20480 --seed 11 || { echo "[a250_note5] FAILED $t"; exit 1; }
done
[ "${DRY:-0}" = 1 ] && exit 0
$PY scripts/launch/a241_recover.py $O
