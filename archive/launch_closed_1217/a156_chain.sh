#!/bin/bash
# a156 (11-01): Qwen3-8B data at commit threshold t=.22 (amendment 102).  CPU cuts/assign are done (a156_q8t.py all_cpu); this chain runs the screen rounds as GPU jobs (priority 95,
#   names pm893_q8t22_scr<r>_g<g>, skipped if a job of that name already exists), then final (B set, smoke, pairrows, report).  Idempotent: rerun = continue.  Touches no other job.
# usage: setsid nohup bash a156_chain.sh >> /hdd_data/seungpil/scratch/logs/a156_chain.log 2>&1 < /dev/null &
cd /home/ubuntu/seungpil/metacognition-math
D=/hdd_data/seungpil/scratch; A=$D/analysis/u_checks_0925; PY=/hdd_data/seungpil/envs/verl09/bin/python; Q=/hdd_data/seungpil/envs/simplerl/bin/python; M=$D/models/Qwen3-8B
export CUDA_VISIBLE_DEVICES_CPU= TMPDIR=/hdd_data/seungpil/tmp HF_HOME=$D/hf_home PROMPT_VARIANT=plain
say() { echo "$(date +%m-%d_%H:%M) [a156_chain] $*"; }
jobstate() { python3 - "$1" <<'P'
import json,glob,sys
for st in ("pending","running","done","failed","aborted","cancelled"):
    for f in glob.glob(f"/hdd_data/seungpil/queue/{st}/*.json"):
        try: j=json.load(open(f))
        except Exception: continue
        if j.get("name")==sys.argv[1]: print(st if st in ("pending","running") else f"{st}:{j.get('exit_code')}"); sys.exit()
print("")
P
}
subonce() { [ -z "$(jobstate $1)" ] || { say "$1 already there ($(jobstate $1)) - skip"; return 0; }
  $Q scripts/local/gpu_queue.py submit --name $1 --priority $2 --need-mb $3 --gpus $4 --cmd "$5" > /dev/null && say "submitted $1 (p$2, need $3 MB)"; }
waitjob() { until [[ "$(jobstate $1)" =~ ^(done|failed|aborted|cancelled) ]]; do sleep 120; done; }
r=1
while [ $r -le 4 ]; do
  out=$(CUDA_VISIBLE_DEVICES= $PY $A/a156_q8t.py plan $r 2>&1); say "plan $r: $(echo "$out" | grep -a 'round\|part\|reused' | tr '\n' ' ')"
  N=$(echo "$out" | grep -ao 'NEW=[0-9]*' | tail -1 | cut -d= -f2); [ -n "$N" ] || { say "plan round $r failed: $(echo "$out" | tail -3)"; exit 1; }
  [ "$N" = 0 ] && break
  for g in 0 1 2 3; do subonce pm893_q8t22_scr${r}_g$g 95 70000 1 "MN=q8t22 MODEL=$M bash $A/a153_screen.sh $r $g"; done
  for g in 0 1 2 3; do waitjob pm893_q8t22_scr${r}_g$g; [ "$(jobstate pm893_q8t22_scr${r}_g$g)" = "done:0" ] || { say "pm893_q8t22_scr${r}_g$g $(jobstate pm893_q8t22_scr${r}_g$g) - stop"; exit 2; }; done
  r=$((r + 1))
done
CUDA_VISIBLE_DEVICES= $PY $A/a156_q8t.py final 2>&1 | grep -a "^\[a152\]\|^\[a156\]" | while read -r l; do say "data: ${l:0:1500}"; done
[ -s $D/data/pm893/q8_t0.22/pm893_q8t22_B_train.parquet ] || { say "final B set missing"; exit 3; }
CUDA_VISIBLE_DEVICES= $PY $A/a156_q8t.py smokemix 2>&1 | grep -a "smoke mix" | while read -r l; do say "$l"; done
say "done"
