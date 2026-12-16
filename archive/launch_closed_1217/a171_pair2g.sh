#!/bin/bash
# a171 (11-05): COPY of a170_pair.sh; only change: CUDA_VISIBLE_DEVICES in ascending order.
# a170 (11-05): two-GPU runs on the one-GPU-per-worker queue (gpu_queue.py workers are NOT changed or restarted).
#   A pair = two queue jobs with the SAME priority, submitted by a170_submit_pair.sh:
#     partner : records its GPU, runs nothing, holds the GPU until the lead is done
#     lead    : waits for the partner, then runs CMD with CUDA_VISIBLE_DEVICES=<own>,<partner> and N_GPUS=2; writes lead.done (rc) at exit (trap)
#   State dir /hdd_data/seungpil/queue/pairs/<PAIR>/ : partner.gpu partner.pid lead.gpu lead.pid claimed cancel lead.done partner.timeout lock log
#   usage (queue jobs only):  bash a170_pair.sh partner PAIR      |      bash a170_pair.sh lead PAIR 'CMD'
#   env: PAIR_LEAD_WAIT_S (lead waits for partner, default 21600 = 6 h) · PAIR_PARTNER_WAIT_S (partner waits for a lead that has not claimed it, default 43200)
#        PAIR_POLL_S (20) · PAIR_DISK_MAX (lead waits while /hdd_data use >= this %, default 81) · PAIR_DISK_WAIT_S (21600) · PAIR_NEED_MB (70000, only logged)
#   Rules: once the lead has claimed the partner, the partner leaves ONLY when lead.done exists or the lead process is gone (the worker must never hand a GPU in use
#          to another job). Lead gives up (no partner / disk) -> writes cancel, rc 5/6; a partner that starts later sees cancel and leaves (rc 0).
#          Partner gives up before any claim -> removes partner.gpu under the lock, rc 4. Partner rc = 0 if the lead's rc was 0, else 9.
set -uo pipefail
ROLE=${1:?partner|lead}; PAIR=${2:?PAIR}; P=/hdd_data/seungpil/queue/pairs/$PAIR; mkdir -p "$P"
G=${CUDA_VISIBLE_DEVICES:?no CUDA_VISIBLE_DEVICES (run through the queue)}
POLL=${PAIR_POLL_S:-20}; t0=$(date +%s)
log() { echo "$(date +%m-%d_%H:%M:%S) [a170 $ROLE gpu=$G] $*" | tee -a "$P/log"; }
alive() { local p; p=$(cat "$P/$1.pid" 2>/dev/null) && [ -n "$p" ] && kill -0 "$p" 2>/dev/null; }
locked() { ( flock -x 9; "$@" ) 9>"$P/lock"; }

if [ "$ROLE" = partner ]; then
  reg() { [ -e "$P/cancel" ] && return 10; [ -e "$P/lead.done" ] && return 11; echo "$G" > "$P/partner.gpu"; echo $$ > "$P/partner.pid"; return 0; }
  locked reg; r=$?
  [ $r = 10 ] && { log "lead already cancelled - leaving"; exit 0; }
  [ $r = 11 ] && { log "lead already done - leaving"; exit 0; }
  log "registered (pid $$), waiting for the lead"
  give_up() { [ -e "$P/claimed" ] && return 1; rm -f "$P/partner.gpu"; touch "$P/partner.timeout"; return 0; }
  while :; do
    if [ -e "$P/lead.done" ]; then rc=$(cat "$P/lead.done" 2>/dev/null); log "lead done rc=$rc - releasing GPU"; [ "$rc" = 0 ] && exit 0 || exit 9; fi
    if [ -e "$P/claimed" ]; then
      alive lead || { sleep 5; [ -e "$P/lead.done" ] && continue; log "lead process gone without lead.done - releasing GPU"; exit 3; }
    else
      [ -e "$P/cancel" ] && { log "lead cancelled - leaving"; exit 0; }
      if [ $(( $(date +%s) - t0 )) -ge "${PAIR_PARTNER_WAIT_S:-43200}" ]; then
        if locked give_up; then log "no lead claimed me in ${PAIR_PARTNER_WAIT_S:-43200}s - giving up"; exit 4; fi
      fi
    fi
    sleep "$POLL"
  done
fi

[ "$ROLE" = lead ] || { echo "ROLE=partner|lead" >&2; exit 2; }
CMD=${3:?CMD}
echo $$ > "$P/lead.pid"; echo "$G" > "$P/lead.gpu"
trap 'rc=$?; echo $rc > "$P/lead.done.tmp" && mv -f "$P/lead.done.tmp" "$P/lead.done"; log "exit rc=$rc"' EXIT
trap 'exit 143' TERM INT HUP
log "lead started (pid $$), waiting for a partner"
claim() { [ -s "$P/partner.gpu" ] && alive partner && [ ! -e "$P/cancel" ] && touch "$P/claimed" && cat "$P/partner.gpu"; }
cancel() { touch "$P/cancel"; }
PG=
while :; do
  PG=$(locked claim) && [ -n "$PG" ] && break
  if [ $(( $(date +%s) - t0 )) -ge "${PAIR_LEAD_WAIT_S:-21600}" ]; then locked cancel; log "no partner in ${PAIR_LEAD_WAIT_S:-21600}s - cancelled"; exit 5; fi
  sleep "$POLL"
done
[ "$PG" != "$G" ] || { locked cancel; log "partner GPU = own GPU ($G) - refusing"; exit 7; }
log "claimed partner GPU $PG (free $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$PG" 2>/dev/null) MiB, need ${PAIR_NEED_MB:-70000})"
td=$(date +%s)
while u=$(df --output=pcent /hdd_data | tail -1 | tr -dc 0-9); [ "$u" -ge "${PAIR_DISK_MAX:-81}" ]; do
  [ $(( $(date +%s) - td )) -lt "${PAIR_DISK_WAIT_S:-21600}" ] || { log "/hdd_data ${u}% >= ${PAIR_DISK_MAX:-81}% for ${PAIR_DISK_WAIT_S:-21600}s - giving up"; exit 6; }
  log "/hdd_data ${u}% >= ${PAIR_DISK_MAX:-81}% - waiting"; sleep 600
done
export CUDA_VISIBLE_DEVICES="$(printf "%s\n" "$G" "$PG" | sort -n | paste -sd,)" N_GPUS=2   # a171: ascending GPU order (pm893_q8_2g_smoke_B failed with "7,0": NCCL duplicate GPU)
log "running on GPUs $CUDA_VISIBLE_DEVICES: $CMD"
bash -c "$CMD"
