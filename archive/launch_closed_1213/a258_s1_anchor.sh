#!/bin/bash
# a258 stage 1 (12-09): tool proof + anchor for Qwen3-4B-Base. CPU waiter (setsid nohup; never edit after start).
#   1 submits 5 eval jobs ev_B4base_init_step0_<set> (a258_eval_one.sh, prio 133; public RLRT Base prompt, k=16, T .7, 30,720 tokens)
#   2 waits for eval/f_B4base_init_step0_<set>/summary.json (graded) of aime24 aime25 aime26 hmmt25 hmmt26
#   3 anchor = RLRT paper Table (Qwen3-4B-Base avg@16): AIME24 9.6 · AIME25 6.9 · AIME26 6.5 · HMMT26 3.6.
#     PASS = each of the 4 within 7 points of the paper AND their mean within 4 points of the paper mean (6.65); else STOP (prompt mismatch).
#   4 PASS -> starts stage 2 (a258_s2_data.sh chain) and exits. Verdict + numbers -> logs/a258_journal.md and eval/a258_anchor.json.
# usage: setsid nohup bash scripts/launch/a258_s1_anchor.sh >> /hdd_data/seungpil/scratch/logs/a258_s1.log 2>&1 < /dev/null &
set -uo pipefail
D=/hdd_data/seungpil/scratch; L=/home/ubuntu/seungpil/metacognition-math/scripts/launch; J=$D/logs/a258_journal.md
PYQ=/hdd_data/seungpil/envs/simplerl/bin/python; M=$D/models/Qwen3-4B-Base; N=B4base_init_step0; SETS="aime24 aime25 aime26 hmmt25 hmmt26"
cd /home/ubuntu/seungpil/metacognition-math
log() { echo "- $(date +%m-%d\ %H:%M) [a258 s1] $*" | tee -a $J; }
jobstate() { python3 - "$1" <<'PYX'
import json,glob,sys
for st in ("running","pending","done","failed","aborted","cancelled"):
    for f in glob.glob(f"/hdd_data/seungpil/queue/{st}/*.json"):
        try: j=json.load(open(f))
        except Exception: continue
        if j.get("name")==sys.argv[1]: print(st); sys.exit()
print("")
PYX
}
[ -s $M/config.json ] || { log "STOP: model missing $M"; exit 1; }
for s in $SETS; do
  [ -s $D/eval/f_${N}_$s/texts.jsonl ] && continue; [ -n "$(jobstate ev_${N}_$s)" ] && continue
  $PYQ scripts/local/gpu_queue.py submit --name ev_${N}_$s --priority 133 --need-mb 70000 --cmd "bash $L/a258_eval_one.sh $N $M $s" > /dev/null && log "submitted ev_${N}_$s (p133)"
done
for s in $SETS; do
  until [ -s $D/eval/f_${N}_$s/summary.json ]; do
    st=$(jobstate ev_${N}_$s); [[ "$st" =~ ^(failed|aborted|cancelled)$ ]] && { log "STOP: ev_${N}_$s $st (logs/queue_ev_${N}_$s.log)"; exit 2; }
    if [ "$st" = done ] && [ -s $D/eval/f_${N}_$s/texts.jsonl ]; then sleep 600; [ -s $D/eval/f_${N}_$s/summary.json ] || { log "STOP: $s graded summary missing"; exit 2; }; fi
    sleep 300; done
done
V=$(python3 - <<'PYX'
import json
D = "/hdd_data/seungpil/scratch/eval/f_B4base_init_step0_"; paper = {"aime24": 9.6, "aime25": 6.9, "aime26": 6.5, "hmmt26": 3.6}
out = {}
for s in ("aime24", "aime25", "aime26", "hmmt25", "hmmt26"):
    S = json.load(open(D + s + "/summary.json")); rows = [json.loads(x) for x in open(D + s + "/texts.jsonl")]
    nt = sorted(r["n_tok"] for r in rows)
    out[s] = {"acc": round(100 * S["acc"], 1), "trunc": round(sum(r["truncated"] for r in rows) / len(rows), 3), "tok_median": nt[len(nt) // 2],
              "no_box": round(sum(not r["final_answer"] for r in rows) / len(rows), 3)}
ok4 = all(abs(out[s]["acc"] - p) <= 7 for s, p in paper.items())
m, pm = sum(out[s]["acc"] for s in paper) / 4, sum(paper.values()) / 4
res = {"sets": out, "paper": paper, "mean4": round(m, 2), "paper_mean4": pm, "five_set_mean": round(sum(v["acc"] for v in out.values()) / 5, 2),
       "pass": bool(ok4 and abs(m - pm) <= 4)}
json.dump(res, open("/hdd_data/seungpil/scratch/eval/a258_anchor.json", "w"), indent=1)
print(("PASS " if res["pass"] else "FAIL ") + json.dumps(res))
PYX
)
log "anchor ${V}"
case "$V" in PASS*) ;; *) log "STOP: anchor far from the paper -> prompt/eval mismatch; stage 2 not started"; exit 3 ;; esac
setsid nohup bash $L/a258_s2_data.sh chain >> $D/logs/a258_s2.log 2>&1 < /dev/null &
log "stage 2 started (pid $!)"
