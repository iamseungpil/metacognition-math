#!/bin/bash
# a244 (12-04): ONE queue job (1 GPU) that builds the thinking-mode Qwen3-8B RLBT data and the weighted baseline set (= data block of a211_q17_20k.sh
#   with MN=q8k, run in-line on this job's GPU instead of as 4 parallel jobs; + the fixed length filter a244_maxp_fix.py).
#   0 select : the 8B pool gives only 720 eligible problems (< 893, select_short.json, all 6,400 pool problems generated -> cannot grow).
#              ALLOW_SHORT=1 copies select_short.json -> select.json (pool_0..3 + pm893_q8k_pub_train.parquet already hold these 720 problems).
#   1 box    : a176_prep.sh g (mid + box scores, MC_THINK=1) for g = 0..3, sequential on this GPU
#   2 CPU    : a176_data.py thr / cut / assign
#   3 screen : up to 4 rounds: a176_data.py plan r -> a153_screen.sh r g (g = 0..3, this GPU, MC_THINK=1 MC_PREFIX_BUDGET=30720 as a211)
#   4 CPU    : final -> pm893_q8k_B_train.parquet, fill -> report.json (empty_rows)
#   5 CPU    : a244_maxp_fix.py q8k --maxp 20224 -> pm893_q8k_B_train_maxp20224t.parquet + pm893_q8k_pub_train_w3200_maxp20224t.parquet
#   6        : move the held 8B smoke jobs (queue/held_1204_q8k_smoke, partner files first) to pending/
#   Every step skips when its output exists -> resubmit the same command to resume.
# usage (queue only): ALLOW_SHORT=1 bash a244_q8k_data.sh
set -euo pipefail
MN=q8k; D=/hdd_data/seungpil/scratch; A=$D/analysis/u_checks_0925; P=$D/data/pm893/$MN; M=$D/models/Qwen3-8B; SB=30720; MAXP=20224
PY=/hdd_data/seungpil/envs/verl09/bin/python; R=/home/ubuntu/seungpil/metacognition-math
cd $R
export TMPDIR=/hdd_data/seungpil/tmp HF_HOME=$D/hf_home MC_THINK=1 PROMPT_VARIANT=plain
: "${CUDA_VISIBLE_DEVICES:?run through the GPU queue}"
DP="env CUDA_VISIBLE_DEVICES= MC_THINK=1 $PY $A/a176_data.py"
say() { echo "$(date +%m-%d_%H:%M) [a244 q8k data] $*"; }

# 0 select
if [ ! -s $P/select.json ]; then
  [ "${ALLOW_SHORT:-0}" = 1 ] && [ -s $P/select_short.json ] || { say "select.json missing (set ALLOW_SHORT=1 to use the 720-problem select_short.json)"; exit 2; }
  cp $P/select_short.json $P/select.json; say "select.json <- select_short.json ($(python3 -c "import json;print(json.load(open('$P/select.json'))['drawn'])") problems)"
fi
[ -s $P/lenstats.json ] || $DP lenstats $MN 2>&1 | grep -a "LENSTATS" || true
# 1 box scores (mid + box), sequential
for g in 0 1 2 3; do MN=$MN MODEL=$M bash $A/a176_prep.sh $g; done
# 2 thr / cut / assign
[ -s $P/thr.json ] || $DP thr $MN 2>&1 | grep -a "THR"
$DP cut $MN 2>&1 | grep -a "cut ok\|Error"
$DP assign $MN 2>&1 | grep -a "ASSIGN\|already" | cut -c1-600 || true
# 3 screen rounds
r=1; while [ $r -le 4 ]; do
  out=$($DP plan $MN $r 2>&1); N=$(echo "$out" | grep -ao 'NEW=[0-9]*' | tail -1 | cut -d= -f2); [ -n "$N" ] || { say "plan $r failed"; echo "$out" | tail -20; exit 4; }
  say "round $r NEW=$N"; [ "$N" = 0 ] && break
  for g in 0 1 2 3; do MC_PREFIX_BUDGET=$SB MN=$MN MODEL=$M bash $A/a153_screen.sh $r $g; done
  r=$((r + 1)); done
# 4 final / fill
$DP final $MN 2>&1 | grep -a "FINAL" | cut -c1-800 || true; [ -s $P/pm893_${MN}_B_train.parquet ] || { say "final B set missing"; exit 6; }
grep -qs empty_rows $P/pm893_${MN}_report.json || { $DP fill $MN 2>&1 | grep -a "a171\|Error" || true; }
grep -qs empty_rows $P/pm893_${MN}_report.json || { say "fill failed"; exit 7; }
# 5 length filter (trainer length = turn1 prompt + prefix) + weighted baseline set
[ -s $P/pm893_${MN}_pub_train_w3200_maxp${MAXP}t.parquet ] || env CUDA_VISIBLE_DEVICES= $PY scripts/launch/a244_maxp_fix.py $MN --maxp $MAXP
say "data ready: $(cat $P/pm893_${MN}_pub_train_w3200_maxp${MAXP}t.summary.json | tr -d '\n ')"
# 6 release the held smoke jobs
H=/hdd_data/seungpil/queue/held_1204_q8k_smoke
if [ -d $H ]; then for f in $(ls $H/*.json 2>/dev/null | sort); do mv "$f" /hdd_data/seungpil/queue/pending/ && say "released $(basename $f)"; sleep 1; done; fi
say "done"
