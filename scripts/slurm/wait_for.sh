#!/usr/bin/env bash
# Wait until one of the conditions holds, print it and exit (for a background watcher; no Slurm queries).
#   usage: bash scripts/slurm/wait_for.sh HOURS COND [COND ...]
#   COND = PATH                 the file or folder exists
#        | grep:FILE:PATTERN    FILE has a line matching the extended regex PATTERN
#        | count:GLOB:N         at least N paths match GLOB (quote it)
# Checks every 3-4 minutes; prints "TRIGGER <cond>" or "TRIGGER none in HOURS h".
set -uo pipefail
H=${1:?usage: wait_for.sh HOURS COND...}; end=$((SECONDS + H * 3600)); shift
hit() { case "$1" in
  grep:*) local r=${1#grep:}; grep -qaE "${r#*:}" "${r%%:*}" 2>/dev/null ;;
  count:*) local r=${1#count:}; local n; n=$(compgen -G "${r%:*}" | wc -l); [ "$n" -ge "${r##*:}" ] ;;
  *) [ -e "$1" ] ;; esac; }
while [ $SECONDS -lt $end ]; do
  for c in "$@"; do hit "$c" && { echo "$(date +%T) TRIGGER $c"; exit 0; }; done
  sleep $((180 + RANDOM % 60))
done
echo "$(date +%T) TRIGGER none in $H h"
