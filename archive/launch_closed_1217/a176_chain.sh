#!/bin/bash
# a176 (11-06): THINKING-mode pipeline (MC_THINK=1) for Qwen3-1.7B (MN=q17k) / Qwen3-8B (MN=q8k) = a153_chain + a171_chain with new names (pm893_<MN>_*), nothing shared with q17t44/q8t22.
#   base evals (a176_base_eval.sh) -> attempts a150_gen.py (x4 at the whole-solution cap, 6,400 pool in 16 shards) -> a176_data.py select (1-3 of 4 right, 893 drawn) + lenstats
#   -> [q17k: public arms GRPO/RLRT/RLSD/SDPO-EMA start] -> box scores (a176_prep.sh x4) -> thr (pass rate ~ .757) -> cut -> assign -> screen rounds (a153_screen.sh, 8 x 8,192)
#   -> final -> fill (empty first attempts) -> smokemix -> RLBT (B) · GRPO first-attempt continuation (grpopfx) · Pair-SFT; per run sel_ (a157 hdev+2026) then f_ (a176_eval.sh) at 20/40/60/100.
#   Caps: prompt+prefix = whole solution = attempt generation cap = 24,576 (1.7B) / 32,768 (8B) ; RLBT continuation 7,168 ; evals 38,912. All jobs priority PS (101).
#   Trainings wait for flags/a176_<MN>_go (touched by hand after the smokes). q8k: RL runs are 2-GPU pairs (a171_submit_pair.sh) and start only after flags/a176_q8k_go exists (set by hand after the 1.7B smokes) and after the 2-GPU smokes of this chain
#        (pub RLRT, B on the smoke mix, Pair-SFT 1 GPU) passed; at most flags/a176_q8k_cap (default 2) RL pairs active, /hdd_data < 82 %.
#   Idempotent (jobs already in the queue are skipped) -> restart = same command. usage: MN=q17k setsid nohup bash a176_chain.sh >> logs/a176_chain_q17k.log 2>&1 < /dev/null &
cd /home/ubuntu/seungpil/metacognition-math
MN=${MN:?MN}; PS=${PS:-101}; D=/hdd_data/seungpil/scratch; A=$D/analysis/u_checks_0925; P=$D/data/pm893/$MN; F=$D/flags; LG=$D/logs
PY=/hdd_data/seungpil/envs/verl09/bin/python; Q=/hdd_data/seungpil/envs/simplerl/bin/python
case "$MN" in q17k) M=$D/models/Qwen3-1.7B; MAXP=24576; WC=24576; SB=24576 ;; q8k) M=$D/models/Qwen3-8B; MAXP=32768; WC=32768; SB=30720 ;; *) exit 2 ;; esac   # SB: screen engine budget (8192 + SB + 2048 <= 40,960)
export TMPDIR=/hdd_data/seungpil/tmp HF_HOME=$D/hf_home MC_THINK=1 PROMPT_VARIANT=plain
mkdir -p $F $LG $D/data/std3200/logs
E="cd /home/ubuntu/seungpil/metacognition-math && MC_THINK=1 PROMPT_VARIANT=plain HF_HOME=$D/hf_home HF_DATASETS_OFFLINE=1 VLLM_USE_DEEP_GEMM=0 MC_EAGER=0 TMPDIR=/hdd_data/seungpil/tmp"
DP="env CUDA_VISIBLE_DEVICES= MC_THINK=1 $PY $A/a176_data.py"
say() { echo "$(date +%m-%d_%H:%M) [a176_chain $MN] $*"; }
jobstate() { python3 - "$1" <<'PYX'
import json,glob,sys
for st in ("pending","running","done","failed","aborted","cancelled"):
    for f in glob.glob(f"/hdd_data/seungpil/queue/{st}/*.json"):
        try: j=json.load(open(f))
        except Exception: continue
        if j.get("name")==sys.argv[1]: print(st if st in ("pending","running") else f"{st}:{j.get('exit_code')}"); sys.exit()
print("")
PYX
}
subonce() { [ -z "$(jobstate $1)" ] || { say "$1 already there ($(jobstate $1)) - skip"; return 0; }
  $Q scripts/local/gpu_queue.py submit --name $1 --priority $2 --need-mb $3 --cmd "$4" > /dev/null && say "submitted $1 (p$2)"; }
subpair() { [ -z "$(jobstate $1)" ] || { say "$1 already there ($(jobstate $1)) - skip"; return 0; }
  bash $A/a171_submit_pair.sh $1 $2 $3 "$4" > /dev/null && say "submitted 2-GPU pair $1 (p$2)"; }
waitjob() { until [[ "$(jobstate $1)" =~ ^(done|failed|aborted|cancelled) ]]; do sleep 120; done; }
okjob() { [ "$(jobstate $1)" = "done:0" ]; }
nan_free() { ! grep -aiE "\bnan\b" "$@" 2>/dev/null | grep -aiE "grad_norm|loss" | head -1 | grep -q .; }

# ── evals: sel_ (hdev + 2026) first, then f_ (contests; wide at 100) ──
eval_ours() {   # $1 = kn (B|grpopfx) $2 = step
  local n=pm893_${MN}_${1}_s3_step$2 K=$D/checkpoints/keep_pm893_$MN W=0; [ $2 -lt 100 ] || W=1
  until [ -e $K/$n/.kept ]; do [[ "$(jobstate pm893_${MN}_${1}_s3)" =~ ^(failed|aborted|cancelled) ]] && { say "pm893_${MN}_${1}_s3 ended without step $2"; return; }; sleep 300; done
  subonce sel_$n $PS 70000 "MC_THINK=1 bash $A/a157_sel_eval.sh $n $K/$n/actor"; waitjob sel_$n
  subonce f_$n $PS 70000 "PROMPT_VARIANT=plain bash $A/a176_eval.sh $n $K/$n/actor $W"
}
eval_pub() {    # $1 = arm $2 = step $3 = ranks
  local n=pub_pm893_${MN}_${1}_s3_step$2 C=$D/checkpoints/pub/pm893_${MN}_${1}_s3 W=0; [ $2 -lt 100 ] || W=1
  until [ "$(cat $C/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)" -ge $2 ] && [ -s $C/global_step_$2/actor/model_world_size_${3}_rank_$(($3 - 1)).pt ]; do
    [[ "$(jobstate pm893_${MN}_${1}_s3)" =~ ^(failed|aborted|cancelled) ]] && { say "pm893_${MN}_${1}_s3 ended without step $2"; return; }; sleep 300; done
  sleep 120
  subonce sel_$n $PS 70000 "MC_THINK=1 bash $A/a157_sel_eval.sh $n $C/global_step_$2/actor"; waitjob sel_$n
  subonce f_$n $PS 70000 "PROMPT_VARIANT=plain bash $A/a176_eval.sh $n $C/global_step_$2/actor $W $C"
}
pubcmd() { echo "export STEPS=${2:-100}; cd $A && MODEL_PATH=$M PUB_DATA=$P/pm893_${MN}_pub_train.parquet LPFX=pm893_${MN}_ KEEP_STEPS='20 40 60 100' RLRT_EPS=0.5 PUB_THINK=true RESP_LEN=$WC $3 ARM=$1 SEED=3 bash a176_pub_train.sh"; }
ourcmd() { echo "TRUNC_R=0 $([ $1 = B ] && echo 'CUT_MAX=999 ')JOBNAME=pm893_${MN}_$([ $1 = B ] && echo B || echo grpopfx)_s3 MN=$MN MODE=$1 SEED=3 LSTEPS=100 bash $A/a176_train.sh"; }
q8_gate() {     # wait until the 8B RL runs may start: go flag + cap + disk
  until [ -e $F/a176_q8k_go ]; do sleep 600; done
  while :; do
    local u act; u=$(df --output=pcent /hdd_data | tail -1 | tr -dc 0-9)
    act=$(python3 - <<'PYX'
import json,glob
n=0
for st in ("pending","running"):
    for f in glob.glob(f"/hdd_data/seungpil/queue/{st}/*.json"):
        try: j=json.load(open(f))
        except Exception: continue
        nm=j.get("name","")
        n+=nm.startswith("pm893_q8k_") and not nm.endswith("_hold") and "pairshr" not in nm and "smk" not in nm
print(n)
PYX
)
    [ "$u" -lt 82 ] && [ "$act" -lt "$(cat $F/a176_q8k_cap 2>/dev/null || echo 2)" ] && return 0
    sleep 600
  done
}

say "start (pid $$) model $M caps prefix $MAXP whole $WC"
# ── base evals (independent of the data) ──
subonce a176_base_$MN $PS 70000 "bash $A/a176_base_eval.sh ${MN}_base $M"

# ── attempts: all 16 shards (6,400 problems; the 64-problem smoke had only 22 % eligible for 1.7B -> 3,200 would give < 893) ──
gen() { local s; for s in "$@"; do
    subonce a176_gen_${MN}_s$s $PS $([ $MN = q8k ] && echo 70000 || echo 50000) "$E $PY $A/a150_gen.py --model $M --tag $MN --shard $s --nshard 16 --max_tokens $WC >> $D/data/std3200/logs/gen_${MN}_s$s.log 2>&1"; done
  for s in "$@"; do waitjob a176_gen_${MN}_s$s; okjob a176_gen_${MN}_s$s || { say "a176_gen_${MN}_s$s $(jobstate a176_gen_${MN}_s$s) - stop"; exit 1; }; done; }
if [ ! -s $P/select.json ]; then
  gen 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15
  $DP select $MN 2>&1 | grep -a "^\[a153\] SELECT\|SHORT" | while read -r l; do say "select: ${l:0:1200}"; done
fi
[ -s $P/select.json ] || { say "select failed"; exit 2; }
[ -s $P/lenstats.json ] || $DP lenstats $MN 2>&1 | grep -a LENSTATS | while read -r l; do say "$l"; done

# ── public arms (1.7B: one GPU each, right away; 8B: pairs after the gate) ──
PUBS="grpo rlrt rlsd_paper sdpo_ema"
if [ $MN = q17k ]; then (   # background: the data stage below does not wait for the go flag
  until [ -e $F/a176_q17k_go ]; do sleep 600; done      # set by hand after the 1.7B smokes passed
  for arm in $PUBS; do subonce pm893_${MN}_${arm}_s3 $PS 60000 "$(pubcmd $arm)"; for s in 20 40 60 100; do eval_pub $arm $s 1 & done; done
  wait ) &
fi

# ── first-attempt data ──
if ! grep -qs empty_rows $P/pm893_${MN}_report.json; then
  for g in 0 1 2 3; do subonce a176_${MN}_box_g$g $PS 70000 "MN=$MN MODEL=$M bash $A/a176_prep.sh $g"; done
  for g in 0 1 2 3; do waitjob a176_${MN}_box_g$g; okjob a176_${MN}_box_g$g || { say "a176_${MN}_box_g$g $(jobstate a176_${MN}_box_g$g) - data stop"; wait; exit 3; }; done
  [ -s $P/thr.json ] || $DP thr $MN 2>&1 | grep -a "THR" | while read -r l; do say "$l"; done
  $DP cut $MN 2>&1 | grep -a "cut ok\|Error" | while read -r l; do say "$l"; done
  $DP assign $MN 2>&1 | grep -a "ASSIGN\|already" | while read -r l; do say "assign: ${l:0:1200}"; done
  r=1
  while [ $r -le 4 ]; do
    out=$($DP plan $MN $r 2>&1); say "plan $r: $(echo "$out" | grep -a 'round' | cut -c1-500)"
    N=$(echo "$out" | grep -ao 'NEW=[0-9]*' | tail -1 | cut -d= -f2); [ -n "$N" ] || { say "plan $r failed: $(echo "$out" | tail -3)"; wait; exit 4; }
    [ "$N" = 0 ] && break
    for g in 0 1 2 3; do subonce a176_${MN}_scr${r}_g$g $PS 70000 "MC_THINK=1 MC_PREFIX_BUDGET=$SB MN=$MN MODEL=$M bash $A/a153_screen.sh $r $g"; done
    for g in 0 1 2 3; do waitjob a176_${MN}_scr${r}_g$g; okjob a176_${MN}_scr${r}_g$g || { say "a176_${MN}_scr${r}_g$g $(jobstate a176_${MN}_scr${r}_g$g) - stop"; wait; exit 5; }; done
    r=$((r + 1))
  done
  $DP final $MN 2>&1 | grep -a "^\[a152\] FINAL" | while read -r l; do say "data: ${l:0:1500}"; done
  [ -s $P/pm893_${MN}_B_train.parquet ] || { say "final B set missing"; wait; exit 6; }
  $DP fill $MN 2>&1 | grep -a "^\[a171\]\|Error" | while read -r l; do say "$l"; done
  grep -qs empty_rows $P/pm893_${MN}_report.json || { say "fill failed"; wait; exit 7; }
  $DP smokemix $MN 2>&1 | grep -a "smoke mix" | while read -r l; do say "$l"; done
fi
say "data ready: $(python3 -c "import json;r=json.load(open('$P/pm893_${MN}_report.json'));print({k:r.get(k) for k in ('rows','problems_with_rows','empty_rows','rows_with_empty','threshold','pair_rows','candidate_info')})")"

if [ $MN = q17k ]; then
  until [ -e $F/a176_q17k_go ]; do sleep 600; done
  subonce pm893_${MN}_B_s3 $PS 75000 "$(ourcmd B)"
  subonce pm893_${MN}_grpopfx_s3 $PS 75000 "$(ourcmd pfx)"
  subonce pm893_${MN}_pairshr_s3 $PS 75000 "MN=$MN SEED=3 PRIO_F=$PS bash $A/a176_pair.sh"
  for s in 20 40 60 100; do for kn in B grpopfx; do eval_ours $kn $s & done; done
  wait; say "all 1.7B thinking jobs submitted and their evals queued"; exit 0
fi

# ── 8B: 2-GPU smokes, then pairs (gate) ──
smk() {         # $1 name $2 2gpu|1gpu $3 cmd $4 log to check for "step:2 "
  [ -e $F/a176_ok_$1 ] && return 0
  if [ $2 = 2gpu ]; then subpair $1 $PS 75000 "$3"; else subonce $1 $PS 75000 "$3"; fi
  waitjob $1; okjob $1 && { [ -z "$4" ] || { grep -aq "step:2 " $4 && nan_free $4; }; } || { say "SMOKE $1 FAILED ($(jobstate $1)) - see $LG/queue_$1.log"; return 1; }
  touch $F/a176_ok_$1; say "SMOKE $1 ok"
}
until [ -e $F/a176_q8k_go ]; do sleep 600; done
smk pm893_q8k_smk_rlrt 2gpu "$(pubcmd rlrt 2 'SMOKE=1')" $LG/pub_pm893_q8k_rlrt_s3_smoke.log || { wait; exit 8; }
rm -rf $D/checkpoints/pub/pm893_q8k_rlrt_s3_smoke
smk pm893_q8k_smk_B 2gpu "JOBNAME=pm893_q8k_smk_B SMOKE=1 SMOKE_DATA=$P/pm893_q8k_smoke_mix.parquet MN=q8k MODE=B SEED=3 bash $A/a176_train.sh" $LG/queue_pm893_q8k_smk_B.log || { wait; exit 9; }
rm -rf $D/checkpoints/*dapoHpm893q8kB*_smk
smk pm893_q8k_smk_pair 1gpu "MN=q8k SEED=3 SMOKE=1 bash $A/a176_pair.sh" "" || { wait; exit 10; }
for e in B pfx grpo rlrt rlsd_paper sdpo_ema; do
  q8_gate
  case $e in B|pfx) subpair pm893_q8k_$([ $e = B ] && echo B || echo grpopfx)_s3 $PS 75000 "$(ourcmd $e)"; kn=$([ $e = B ] && echo B || echo grpopfx); for s in 20 40 60 100; do eval_ours $kn $s & done ;;
    *) subpair pm893_q8k_${e}_s3 $PS 75000 "$(pubcmd $e)"; for s in 20 40 60 100; do eval_pub $e $s 2 & done ;; esac
  sleep 60
done
subonce pm893_q8k_pairshr_s3 $PS 75000 "MN=q8k SEED=3 PRIO_F=$PS bash $A/a176_pair.sh"
wait; say "all 8B thinking jobs submitted and their evals queued"
