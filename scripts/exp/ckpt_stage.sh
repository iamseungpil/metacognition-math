#!/usr/bin/env bash
# Checkpoints go to node memory first; a background process copies them to /scratch, so a slow file system never stops the training.
# (12-19: saves straight to /scratch took 1-2 hours at times and killed five runs; see docs/INTENT.md.)  Sourced by control.sh and mc/run.sh:
#   SAVE_DIR=$(stage_dir FINAL)     the folder the trainer saves to (trainer.default_local_dir)
#   stage_start FINAL "KEEP STEPS"  empty SAVE_DIR, link the newest step of FINAL into it (resume), start copying
#   stage_finish                    after the trainer ended: wait until every step is copied, then empty SAVE_DIR
# A step counts as saved (latest_checkpointed_iteration.txt in FINAL) only after all its files are written, synced and have the right size.
# A step that is still only in memory when the node dies or the job reaches its time limit is lost; the run then resumes from the step before it.
STAGE_LATEST=latest_checkpointed_iteration.txt
stage_dir() { echo "${RLBT_STAGE:-/dev/shm/seungpil_ckpt}/$(basename "$1")"; }

stage_copy() {   # $1 = step folder in memory, $2 = FINAL; returns non-zero when anything is missing (the step stays in memory and is tried again)
  local s=${1##*_} part=$2/.part_${1##*/}
  rm -rf "$part" && mkdir -p "$part" && (cd "$1" && find . -type d -exec mkdir -p "$part/{}" \; ) || return 1
  (cd "$1" && find . -type f -print0 | xargs -0 -P 4 -I{} sh -c 'cp "$1" "$2/$1" && sync "$2/$1" && [ "$(stat -c %s "$1")" = "$(stat -c %s "$2/$1")" ]' _ {} "$part") || return 1
  rm -rf "$2/global_step_$s" && mv "$part" "$2/global_step_$s" || return 1   # a folder already there is the rest of a save that never finished
  echo "$s" > "$2/.$STAGE_LATEST" && mv "$2/.$STAGE_LATEST" "$2/$STAGE_LATEST"
}

stage_pending() {   # complete steps that are only in memory, oldest first
  local n d; n=$(cat "$1/$STAGE_LATEST" 2>/dev/null) || return 0
  for d in "$1"/global_step_*; do [ -d "$d" ] && [ ! -L "$d" ] && [ "${d##*_}" -le "$n" ] && echo "${d##*_}"; done | sort -n
}

stage_loop() {   # $1 = SAVE_DIR, $2 = FINAL, $3 = steps to keep; ends when the trainer has ended (.done) and nothing is left, or after 10 failed tries at the end
  local s t ended fails=0; local -a todo
  while :; do
    ended=; [ ! -e "$1/.done" ] || ended=1   # read before the list: a step saved just before the end must still be seen
    mapfile -t todo < <(stage_pending "$1")
    if [ ${#todo[@]} = 0 ]; then [ -z "$ended" ] || return 0; sleep "${STAGE_POLL:-20}"; continue; fi
    if [ ${#todo[@]} -gt 3 ]; then for s in "${todo[@]:0:${#todo[@]}-1}"; do   # /scratch is far behind: give up the oldest step that no table needs
      case " $3 " in *" $s "*) ;; *) rm -rf "$1/global_step_$s"; echo "[stage] step $s dropped, ${#todo[@]} steps were waiting"; continue 2 ;; esac; done; fi
    s=${todo[0]}; t=$(date +%s)
    if stage_copy "$1/global_step_$s" "$2"; then rm -rf "$1/global_step_$s"; fails=0; echo "[stage] $(date '+%F %T') step $s copied in $(( $(date +%s) - t )) s"
    else fails=$((fails + 1)); echo "[stage] $(date '+%F %T') step $s NOT copied (try $fails)" >&2
      [ ! -e "$1/.done" ] || [ $fails -lt 10 ] || return 1; sleep "${STAGE_RETRY:-60}"; fi
  done
}

stage_start() {
  STAGE=$(stage_dir "$1"); STAGE_FINAL=$1; local n
  rm -rf "$STAGE"; mkdir -p "$STAGE" "$1"
  if n=$(cat "$1/$STAGE_LATEST" 2>/dev/null) && [ -d "$1/global_step_$n" ]; then ln -s "$1/global_step_$n" "$STAGE/global_step_$n"; echo "$n" > "$STAGE/$STAGE_LATEST"; echo "[stage] resume from step $n"; fi
  stage_loop "$STAGE" "$1" "${2:-}" & STAGE_PID=$!; STAGE_GUARD=
  if [ -n "${SLURM_JOB_END_TIME:-}" ]; then ( sleep $(( SLURM_JOB_END_TIME - $(date +%s) - 60 )) && rm -rf "$STAGE" ) >/dev/null 2>&1 & STAGE_GUARD=$!; fi   # never leave node memory filled after the job
}

stage_finish() {
  local rc=0; touch "$STAGE/.done"; wait "$STAGE_PID" || rc=$?
  [ ! -e "$STAGE/ABORTED.txt" ] || cp "$STAGE/ABORTED.txt" "$STAGE_FINAL/"
  stage_clean; [ $rc = 0 ] || echo "[stage] the last steps could not be copied to $STAGE_FINAL" >&2; return $rc
}
stage_clean() { [ -z "${STAGE_GUARD:-}" ] || { pkill -P "$STAGE_GUARD"; kill "$STAGE_GUARD"; } 2>/dev/null || true; kill "${STAGE_PID:-}" 2>/dev/null || true; [ -z "${STAGE:-}" ] || rm -rf "$STAGE"; }
