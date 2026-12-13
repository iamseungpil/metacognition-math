#!/usr/bin/env bash
# watch.sh [--dry] VNAME KIND "steps" [BASELINE_NAME]
# Two-stage eval for training checkpoints, so weak checkpoints do not use GPUs for the full test sets.
#   For each local step N (NAME = ${VNAME}_s3_step<N>):
#   1. wait for the checkpoint (same rule as a233_q2_eval_wait.sh). The wait ends with TRAIN_GONE (exit 1) when the
#      training job (queue name rl_<VNAME>_s3_L*, or env TRAIN_JOB=<name or glob> when the job name differs from
#      VNAME) is in failed/ and not in pending/running, or is in none of pending/running/done, or is in done/
#      but the checkpoint is still missing after GRACE seconds.
#        KIND=keep          -> $D/checkpoints/keep_hedge/<NAME>/actor   (ready when .kept exists)
#        KIND=pub:<lineage> -> $D/checkpoints/pub/<lineage>/global_step_<N>/actor
#   2. SCREEN: submit hdev + aime24 at priority 130, wait for both summary.json
#   3. verdict: PASS if hdev_acc >= baseline_hdev_acc + 0.010 AND hdev mean generated tokens <= 25000
#      one line per NAME in $D/logs/screen_verdicts.tsv (columns: time name hdev base_hdev len verdict base_name)
#   4. PASS -> submit aime25 hmmt25 aime26 hmmt26 at priority 105
# Score and length come from f_<NAME>_hdev/summary.json: "acc" and "tok_per_row" (= mean n_tok of texts.jsonl;
#   the same fields pt.py prints).
# Job names are ev_<NAME>_<set> (same as a233), so a job a233 already queued is not submitted twice.
# Resumable: a NAME with a verdict line is not judged again (PASS lines only re-check the 4 later submissions).
#   A screen job in failed/aborted/cancelled gives a FAIL_JOB line and the loop goes to the next step.
#   A screen job in done/ without summary.json gives NO verdict line: it is logged (SCREEN_NO_OUTPUT) and the
#   script exits 3, so a rerun retries (move the done json away, or rerun after the output appears).
#   To retry a FAIL_JOB NAME, delete its line in the tsv and move its failed json away.
# --dry: no waiting, no submitting; print what would be submitted and the verdict line.
# usage: setsid nohup bash scripts/exp/watch.sh VNAME KIND "10 20 40" >> /hdd_data/seungpil/scratch/logs/watch_<VNAME>.log 2>&1 &
set -uo pipefail

DRY=0; ARGS=()
for a in "$@"; do if [ "$a" = --dry ]; then DRY=1; else ARGS+=("$a"); fi; done
set -- "${ARGS[@]}"
VN=${1:?VNAME}; KIND=${2:?KIND keep or pub:<lineage>}; STEPS=${3:?steps}; BASE=${4:-TdecayB0r_s3_step20}

REPO=/home/ubuntu/seungpil/metacognition-math
D=/hdd_data/seungpil/scratch; E=$D/eval; Q=/hdd_data/seungpil/queue
PY=/hdd_data/seungpil/envs/simplerl/bin/python
TSV=$D/logs/screen_verdicts.tsv
SCREEN="hdev aime24"; REST="aime25 hmmt25 aime26 hmmt26"
MARGIN=0.010; MAXLEN=25000; NAP=300; GRACE=900
TJ=${TRAIN_JOB:-rl_${VN}_s3_L*}
cd $REPO

log()     { echo "$(date +%m-%d_%H:%M) [watch $VN] $*"; }
have()    { [ -s "$E/f_$1_$2/summary.json" ]; }                         # have NAME set
field()   { $PY -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$E/f_$1_$2/summary.json" "$3"; }
in_q()    { grep -lqsF "\"name\": \"$1\"" $(printf "$Q/%s/*.json " $2); }  # in_q JOB "dirs"
queued()  { in_q "$1" "pending running done"; }
broken()  { in_q "$1" "failed aborted cancelled" && ! in_q "$1" "pending running"; }
tq()      { local n; while IFS= read -r n; do case "$n" in $1) return 0 ;; esac  # tq GLOB "dirs": a job name matches GLOB
            done < <(grep -ohsE '"name": "[^"]*"' $(printf "$Q/%s/*.json " $2) | cut -d'"' -f4); return 1; }
train_state() {  # live | failed | done | none
  if tq "$TJ" "pending running"; then echo live; elif tq "$TJ" failed; then echo failed
  elif tq "$TJ" done; then echo done; else echo none; fi; }

submit() {  # submit NAME ACT set prio
  local j=ev_$1_$3
  if have "$1" "$3"; then log "$3 output exists"; return; fi
  if queued "$j"; then log "$j already queued"; return; fi
  if broken "$j"; then log "$j is in failed/, not resubmitted"; return; fi
  local cmd="bash $REPO/scripts/exp/eval.sh $1 $2 $3"
  if [ $DRY = 1 ]; then echo "DRY submit --name $j --priority $4 --need-mb 70000 --cmd \"$cmd\""; return; fi
  $PY scripts/local/gpu_queue.py submit --name "$j" --priority "$4" --need-mb 70000 --cmd "$cmd" >/dev/null \
    && log "submitted $j p$4" || log "submit FAILED $j"
}

verdict_of() { awk -F'\t' -v n="$1" '$2 == n {v=$6} END {print v}' "$TSV" 2>/dev/null; }
write_line() {  # write_line NAME hdev base len verdict  (baseline NAME appended as the 7th column)
  local line; line=$(printf '%s\t%s\t%s\t%s\t%s\t%s\t%s' "$(date +%m-%d_%H:%M)" "$@" "$BASE")
  if [ $DRY = 1 ]; then echo "DRY verdict: $line"; return; fi
  [ -s "$TSV" ] || printf 'time\tname\thdev\tbase_hdev\tlen\tverdict\tbase_name\n' > "$TSV"
  echo "$line" >> "$TSV"; log "verdict: $line"
}

have "$BASE" hdev || { echo "no baseline summary $E/f_${BASE}_hdev/summary.json" >&2; exit 2; }
BH=$(field "$BASE" hdev acc)

for s in $STEPS; do
  N=${VN}_s3_step$s
  # 1. checkpoint
  if [ "$KIND" = keep ]; then ACT=$D/checkpoints/keep_hedge/$N/actor; ready() { [ -e $D/checkpoints/keep_hedge/$N/.kept ]; }
  else L=$D/checkpoints/pub/${KIND#pub:}; ACT=$L/global_step_$s/actor
    ready() { [ "$(cat $L/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)" -ge $s ] && [ -f $ACT/model_world_size_1_rank_0.pt ]; }; fi
  v=$(verdict_of "$N")
  if [ -n "$v" ]; then
    log "$N already judged: $v"
    [ "$v" = PASS ] && for t in $REST; do submit "$N" "$ACT" "$t" 105; done
    continue
  fi
  if ! ready; then
    if [ $DRY = 1 ]; then log "$N checkpoint not ready (training job $TJ: $(train_state); would wait or TRAIN_GONE)"; continue; fi
    log "waiting for checkpoint $ACT (training job $TJ)"; donesince=""
    until ready; do
      ts=$(train_state)
      case $ts in
        failed|none) log "TRAIN_GONE: training job $TJ is $ts and $ACT does not exist"; exit 1 ;;
        done) [ -n "$donesince" ] || donesince=$(date +%s)
              if [ $(( $(date +%s) - donesince )) -ge $GRACE ]; then
                log "TRAIN_GONE: training job $TJ is done but $ACT is missing after ${GRACE}s"; exit 1; fi ;;
        live) donesince="" ;;
      esac
      sleep $NAP
    done
    [ "$KIND" = keep ] || sleep 120
  fi
  # 2. screen
  for t in $SCREEN; do submit "$N" "$ACT" "$t" 130; done
  fail=""; noout=""
  while :; do
    ok=1
    for t in $SCREEN; do
      have "$N" "$t" && continue
      ok=0; j=ev_${N}_$t
      if broken "$j"; then fail=$j
      elif in_q "$j" done && ! in_q "$j" "pending running"; then noout=$j; fi
    done
    if [ -n "$noout" ] && [ $DRY = 0 ]; then sleep 60; have "$N" "${noout##*_}" && { noout=""; continue; }; fi
    if [ -n "$noout" ]; then
      log "SCREEN_NO_OUTPUT: $noout is in done/ but $E/f_${N}_${noout##*_}/summary.json is missing; no verdict written, exit 3 (rerun retries)"
      exit 3
    fi
    [ $ok = 1 ] || [ -n "$fail" ] && break
    if [ $DRY = 1 ]; then log "$N screen outputs missing (would wait)"; break; fi
    sleep $NAP
  done
  if [ -n "$fail" ]; then write_line "$N" NA "$BH" NA FAIL_JOB; continue; fi
  [ $ok = 1 ] || continue
  # 3. verdict
  H=$(field "$N" hdev acc); LEN=$(field "$N" hdev tok_per_row)
  V=$(awk -v h="$H" -v b="$BH" -v m=$MARGIN -v l="$LEN" -v x=$MAXLEN 'BEGIN {print (h >= b + m - 1e-9 && l <= x) ? "PASS" : "FAIL"}')
  write_line "$N" "$(printf %.4f "$H")" "$(printf %.4f "$BH")" "$(printf %.0f "$LEN")" "$V"
  # 4. full sets
  [ "$V" = PASS ] && for t in $REST; do submit "$N" "$ACT" "$t" 105; done
done
log "all steps handled"
