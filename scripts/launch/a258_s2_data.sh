#!/bin/bash
# a258 stage 2 (12-09): prerequisite probe + RLBT data for Qwen3-4B-Base = the a234 data path (a234_prep.sh / a234_screen.sh / a234_chain.sh / a234_data.py,
#   rules of a224_data.py / a152_data.py: same 893 DAPO problems and row structure as mc_pfx_hedge_route.parquet) with only these differences:
#   MODEL = BOXJ = Qwen3-4B-Base (the init judge is the init model), PROMPT_VARIANT=base_boxed (a234_prep/a234_screen hard-code plain), screen tokens 7,168.
#   prep G     (GPU job): first attempts k4 / 16,384 tokens / seed 7 / select all -> mid -> box scores -> cut at the first committed \boxed (mc.pool)
#   screen R G (GPU job): 8 continuations per prefix, T 1, 7,168 tokens, seed 11 (mc.probe)
#   chain      (CPU waiter): setup -> 4 prep jobs (prio 133) -> <= 3 screen rounds (prio 133) -> final parquet -> stats + gate -> stage 3.
#   GATE (stop the chain, numbers in logs/a258_journal.md + data/mc_pfx_base4b_1209.stats.json): answer-change share of continuations < .05, or mixed rows
#   (1-7 of 8 continuations correct) < 250.  PASS -> starts a258_s3_arms.sh.  Every step skips when its output exists (rerun = resume).
# usage: setsid nohup bash scripts/launch/a258_s2_data.sh chain >> /hdd_data/seungpil/scratch/logs/a258_s2.log 2>&1 < /dev/null &   (started by stage 1)
set -uo pipefail
D=/hdd_data/seungpil/scratch; A=$D/analysis/u_checks_0925; L=/home/ubuntu/seungpil/metacognition-math/scripts/launch; J=$D/logs/a258_journal.md
PY=/hdd_data/seungpil/envs/verl09/bin/python; PYQ=/hdd_data/seungpil/envs/simplerl/bin/python; Q=/hdd_data/seungpil/queue
M=$D/models/Qwen3-4B-Base
export TG=p893b4base P=$D/data/p893b4base MAXP=8600 OUT=$D/data/mc_pfx_base4b_1209.parquet BOXJ=$M
export PROMPT_VARIANT=base_boxed HF_HOME=$D/hf_home VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 TMPDIR=/hdd_data/seungpil/tmp
cd /home/ubuntu/seungpil/metacognition-math
log() { echo "- $(date +%m-%d\ %H:%M) [a258 s2] $*" | tee -a $J; }
MODE=${1:?chain|prep G|screen R G}

if [ "$MODE" = prep ]; then      # = a234_prep.sh body
  G=${2:?G}; : "${CUDA_VISIBLE_DEVICES:?run through the GPU queue}"; set -e
  [ -s $P/${TG}_pool_$G.summary.json ] || MC_EAGER=0 $PY -m mc.pool --dataset parquet:$P/p893_src_$G.parquet --model_path $M --k 4 --max_tokens 16384 --seed 7 \
    --select all --out $P/${TG}_pool_$G.parquet
  $PY $A/a234_data.py mid $G
  BS=$D/eval/box_scores_${TG}_$G
  [ -e $BS/DONE ] || { $PY -m mc.shift_check --boxes --only_selected --pool_texts $P/${TG}_mid_$G.texts.jsonl --model_path $BOXJ --out_dir $BS && touch $BS/DONE; }
  [ -s $P/${TG}_pfx_$G.summary.json ] || $PY -m mc.pool --pfx_from $P/${TG}_mid_$G.texts.jsonl --commit_scores $BS/box_scores.jsonl \
    --probe_selection $D/eval/probe_commit_selection.json --val $D/data/math_val_plain.parquet --model_path $M --out $P/${TG}_pfx_$G.parquet
  echo "[a258] prep $TG group $G done"; exit 0
fi
if [ "$MODE" = screen ]; then    # = a234_screen.sh body, 7,168 tokens
  R=${2:?R}; G=${3:?G}; : "${CUDA_VISIBLE_DEVICES:?run through the GPU queue}"; set -e
  S=$P/${TG}_scr${R}_$G.sel.json; N=$($PY -c "import json;print(len(json.load(open('$S'))))")
  [ "$N" != 0 ] || { echo "[a258] round $R part $G empty"; exit 0; }
  [ -s $D/eval/${TG}_scr${R}_$G/summary.json ] || MC_EAGER=0 MC_PREFIX_BUDGET=9000 $PY -m mc.probe --model_path $M --selection $S --k 8 --max_tokens 7168 \
    --seed 11 --out_dir $D/eval/${TG}_scr${R}_$G
  echo "[a258] screen round $R part $G ($N rows) done"; exit 0
fi
[ "$MODE" = chain ] || { echo "usage: chain | prep G | screen R G" >&2; exit 2; }

# ── chain (= a234_chain.sh with the two modes above as jobs) ──
sub() { $PYQ scripts/local/gpu_queue.py submit --name $1 --priority 133 --need-mb 70000 --cmd "$2" | grep -oE "\] [0-9]+_[0-9a-f]+" | cut -c3-; }
waitf() { while [ ! -s "$2" ]; do if [ -n "$1" ] && { [ -e $Q/failed/$1.json ] || [ -e $Q/done/$1.json ] || [ -e $Q/aborted/$1.json ] || [ -e $Q/cancelled/$1.json ]; }; then
  sleep 30; [ -s "$2" ] && return 0; return 1; fi; sleep 120; done; }
log "start: MODEL=$M TG=$TG P=$P OUT=$OUT PROMPT_VARIANT=$PROMPT_VARIANT"
$PY $A/a234_data.py setup || { log "STOP: setup failed"; exit 1; }
declare -A JID
for g in 0 1 2 3; do [ -s $P/${TG}_pfx_$g.summary.json ] || { JID[$g]=$(sub a258_prep_$g "bash $L/a258_s2_data.sh prep $g"); log "submitted a258_prep_$g (${JID[$g]})"; }; done
for g in 0 1 2 3; do waitf "${JID[$g]:-}" $P/${TG}_pfx_$g.summary.json || { log "STOP: a258_prep_$g failed (logs/queue_a258_prep_$g.log)"; exit 1; }; done
log "prep done"
for r in 1 2 3; do
  if [ ! -e $P/${TG}_scr${r}_0.sel.json ]; then
    n=$($PY $A/a234_data.py plan $M $r 2>&1 | tee -a $D/logs/a258_plan.log | grep -oE "^NEW [0-9]+" | cut -d' ' -f2)
    log "plan round $r NEW=${n:-?}"; [ -n "$n" ] || { log "STOP: plan round $r failed (logs/a258_plan.log)"; exit 1; }; [ "$n" = 0 ] && break
  fi
  declare -A SJ=()
  for g in 0 1 2 3; do [ -s $D/eval/${TG}_scr${r}_$g/summary.json ] || SJ[$g]=$(sub a258_scr${r}_$g "bash $L/a258_s2_data.sh screen $r $g"); done
  for g in 0 1 2 3; do
    n=$($PY -c "import json;print(len(json.load(open('$P/${TG}_scr${r}_$g.sel.json'))))"); [ "$n" = 0 ] && continue
    waitf "${SJ[$g]:-}" $D/eval/${TG}_scr${r}_$g/summary.json || { log "STOP: a258_scr${r}_$g failed"; exit 1; }
  done
  log "screen round $r done"
done
[ -s ${OUT%.parquet}.summary.json ] || { $PY $A/a234_data.py final $M > $D/logs/a258_final.log 2>&1 || { log "STOP: final failed (logs/a258_final.log)"; exit 1; }; }
V=$(CUDA_VISIBLE_DEVICES= $PY - <<'PYX'
import glob, json, os
import pandas as pd
TG, P, OUT, E = os.environ["TG"], os.environ["P"] + "/", os.environ["OUT"], "/hdd_data/seungpil/scratch/eval/"
C = [json.loads(x) for f in sorted(glob.glob(E + TG + "_scr*_*/texts.jsonl")) for x in open(f)]
W, R = [c for c in C if c["cls"] == "wrong"], [c for c in C if c["cls"] == "right"]
mean = lambda xs, k: round(sum(bool(x[k]) for x in xs) / max(1, len(xs)), 4)  # noqa: E731
cand = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(P + TG + "_pfx_[0-3].parquet"))])
pool = [json.loads(x) for f in sorted(glob.glob(P + TG + "_pool_[0-3].texts.jsonl")) for x in open(f)]
df = pd.read_parquet(OUT); ex = [dict(e) for e in df["extra_info"]]; ps = [float(e["p_succ"]) for e in ex]
s = {"pool_attempts": len(pool), "pool_attempt_wrong_share": round(sum(not r["correct"] for r in pool) / max(1, len(pool)), 4),
     "cut_rows": len(cand), "cut_first_wrong_share": round(float(cand["extra_info"].map(lambda e: str(dict(e)["first_wrong"]) == "True").mean()), 4),
     "continuations": len(C), "answer_change_share": mean(C, "revised"), "reopen_share": mean(C, "reopen"),
     "fix_rate_wrong_first": mean(W, "final_correct"), "break_rate_right_first": mean(R, "broke"), "trunc_share": mean(C, "trunc"),
     "rows": len(df), "problems": len({e["problem_uid"] for e in ex}), "row_first_wrong_share": round(sum(str(e["first_wrong"]) == "True" for e in ex) / len(ex), 4),
     "mixed_rows": sum(0 < p < 1 for p in ps), "mixed_share": round(sum(0 < p < 1 for p in ps) / len(ps), 4),
     "all_right_rows": sum(p == 1 for p in ps), "all_wrong_rows": sum(p == 0 for p in ps)}
s["pass"] = bool(s["answer_change_share"] >= 0.05 and s["mixed_rows"] >= 250)
json.dump(s, open(OUT.replace(".parquet", ".stats.json"), "w"), indent=1)
print(("PASS " if s["pass"] else "FAIL ") + json.dumps(s))
PYX
)
log "stats ${V}; data du $(du -sh $P | cut -f1)"
case "$V" in PASS*) ;; *) log "STOP: prerequisite not met (answer-change share < .05 or mixed rows < 250) -> no training submitted"; exit 3 ;; esac
setsid nohup bash $L/a258_s3_arms.sh >> $D/logs/a258_s3.log 2>&1 < /dev/null &
log "stage 3 started (pid $!)"
