#!/bin/bash
# a171 (11-05, amendment 111): data chain for the RLBT-family rows that cover all 893 problems (a171_unify.py), then (1.7B only) training + eval jobs.
#   screen rounds as GPU jobs a171_<MN>_scr<r>_g<g> (priority PS), final -> fill (empty first attempts) -> smokemix, then for MN=q17t44:
#   pm893_q17t44_B_s3 (101), pm893_q17t44_grpopfx_s3 (99), pm893_q17t44_pairshr_s3 (99) and per-step evals f_ (a153_eval, wide at step 100) + sel_ (a157 hdev/2026).
#   8B (MN=q8t22) stops after the data: its runs need the 2-GPU pairing and are released by hand.  Idempotent: rerun = continue.
# usage: MN=q17t44 PS=101 setsid nohup bash a171_chain.sh >> /hdd_data/seungpil/scratch/logs/a171_chain_<MN>.log 2>&1 < /dev/null &
cd /home/ubuntu/seungpil/metacognition-math
MN=${MN:?MN}; PS=${PS:-101}; D=/hdd_data/seungpil/scratch; A=$D/analysis/u_checks_0925; PY=/hdd_data/seungpil/envs/verl09/bin/python; Q=/hdd_data/seungpil/envs/simplerl/bin/python
case "$MN" in q17t44) M=$D/models/Qwen3-1.7B ;; q8t22) M=$D/models/Qwen3-8B ;; *) exit 2 ;; esac
export TMPDIR=/hdd_data/seungpil/tmp HF_HOME=$D/hf_home PROMPT_VARIANT=plain
say() { echo "$(date +%m-%d_%H:%M) [a171_chain $MN] $*"; }
jobstate() { python3 - "$1" <<'P'
import json,glob,sys
for st in ("pending","running","done","failed","aborted"):
    for f in glob.glob(f"/hdd_data/seungpil/queue/{st}/*.json"):
        try: j=json.load(open(f))
        except Exception: continue
        if j.get("name")==sys.argv[1]: print(st if st in ("pending","running") else f"{st}:{j.get('exit_code')}"); sys.exit()
print("")
P
}
subonce() { [ -z "$(jobstate $1)" ] || { say "$1 already there ($(jobstate $1)) - skip"; return 0; }
  $Q scripts/local/gpu_queue.py submit --name $1 --priority $2 --need-mb $3 --cmd "$4" > /dev/null && say "submitted $1 (p$2)"; }
waitjob() { until [[ "$(jobstate $1)" =~ ^(done|failed|aborted) ]]; do sleep 120; done; }
U="CUDA_VISIBLE_DEVICES= MN=$MN $PY $A/a171_unify.py"
if [ ! -s $D/data/pm893/$MN/pm893_${MN}_smoke_pfx.parquet ] || ! grep -q empty_rows $D/data/pm893/$MN/pm893_${MN}_report.json 2>/dev/null; then
  r=1
  while [ $r -le 4 ]; do
    out=$(eval "$U plan $r" 2>&1); say "plan $r: $(echo "$out" | grep -a 'round\|reused' | tr '\n' ' ' | cut -c1-400)"
    N=$(echo "$out" | grep -ao 'NEW=[0-9]*' | tail -1 | cut -d= -f2); [ -n "$N" ] || { say "plan $r failed: $(echo "$out" | tail -3)"; exit 1; }
    [ "$N" = 0 ] && break
    for g in 0 1 2 3; do subonce a171_${MN}_scr${r}_g$g $PS 70000 "MN=$MN MODEL=$M bash $A/a153_screen.sh $r $g"; done
    for g in 0 1 2 3; do waitjob a171_${MN}_scr${r}_g$g; [ "$(jobstate a171_${MN}_scr${r}_g$g)" = "done:0" ] || { say "a171_${MN}_scr${r}_g$g $(jobstate a171_${MN}_scr${r}_g$g) - stop"; exit 2; }; done
    r=$((r + 1))
  done
  eval "$U final" 2>&1 | grep -a "^\[a152\] FINAL\|^\[a171\]" | while read -r l; do say "data: ${l:0:900}"; done
  [ -s $D/data/pm893/$MN/pm893_${MN}_B_train.parquet ] || { say "final B set missing"; exit 3; }
  eval "$U fill" 2>&1 | grep -a "^\[a171\]\|Error" | while read -r l; do say "$l"; done
  grep -q empty_rows $D/data/pm893/$MN/pm893_${MN}_report.json || { say "fill failed"; exit 4; }
  eval "$U smokemix" 2>&1 | grep -a "smoke mix" | while read -r l; do say "$l"; done
fi
say "data ready: $(python3 -c "import json;r=json.load(open('$D/data/pm893/$MN/pm893_${MN}_report.json'));print({k:r[k] for k in ('rows','problems_with_rows','empty_rows','rows_with_empty','problems_with_rows_incl_empty','threshold','pair_rows')})")"
[ "$MN" = q17t44 ] || { say "8B data done - runs are released by hand"; exit 0; }
subonce pm893_q17t44_B_s3 101 75000 "TRUNC_R=0 CUT_MAX=999 JOBNAME=pm893_q17t44_B_s3 MN=q17t44 MODE=B SEED=3 LSTEPS=100 bash $A/a171_train.sh"
subonce pm893_q17t44_grpopfx_s3 99 75000 "TRUNC_R=0 JOBNAME=pm893_q17t44_grpopfx_s3 MN=q17t44 MODE=pfx SEED=3 LSTEPS=100 bash $A/a171_train.sh"
subonce pm893_q17t44_pairshr_s3 99 75000 "MN=q17t44 SEED=3 bash $A/a171_pair.sh"
K=$D/checkpoints/keep_pm893_q17t44
evals() {   # one checkpoint: hdev/2026 first, then the contest eval (it deletes the raw copy; the merged 1.7B copy is kept)
  local kn=$1 s=$2 n=pm893_q17t44_${1}_s3_step$2; local act=$K/$n/actor W=0; [ $s -lt 100 ] || W=1
  until [ -n "$(ls $act/model_world_size_1_rank_0.pt 2>/dev/null)" ]; do
    [[ "$(jobstate pm893_q17t44_${kn}_s3)" =~ ^(failed|aborted) ]] && { say "pm893_q17t44_${kn}_s3 $(jobstate pm893_q17t44_${kn}_s3) - no eval for step $s"; return; }; sleep 300; done
  subonce sel_$n 100 70000 "bash $A/a157_sel_eval.sh $n $act"; waitjob sel_$n
  subonce f_$n 100 70000 "PROMPT_VARIANT=plain bash $A/a153_eval.sh $n $act $W"
}
for s in 20 40 60 100; do for kn in B grpopfx; do evals $kn $s & done; done
wait
waitjob pm893_q17t44_pairshr_s3
P=$D/models/pm893_q17t44_pairshr_s3; [ -f $P/config.json ] && subonce sel_pm893_q17t44_pairshr_s3 99 70000 "bash $A/a157_sel_eval.sh pm893_q17t44_pairshr_s3 $P"
say "all 1.7B jobs submitted"
