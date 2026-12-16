#!/bin/bash
# a170 (11-05): submit one two-GPU pair (a170_pair.sh) = partner job "<NAME>_hold" + lead job "<NAME>", same priority and need_mb, partner first (older id ->
#   picked first among equal priorities). Job json format = gpu_queue.py submit. DEST = pending (default) or a hold dir (e.g. held_8b) to be moved later
#   (move BOTH files of a pair together, partner first). PAIR id = <NAME>_<epoch> so a resubmission never sees old state files.
# usage: [DEST=pending|held_8b] [PAIR_ENV="PAIR_LEAD_WAIT_S=.. ..."] bash a170_submit_pair.sh NAME PRIORITY NEED_MB 'CMD'
set -euo pipefail
NAME=${1:?NAME}; PR=${2:?PRIORITY}; NEED=${3:?NEED_MB}; CMD=${4:?CMD}; DEST=${DEST:-pending}
A=/hdd_data/seungpil/scratch/analysis/u_checks_0925; QD=/hdd_data/seungpil/queue
PAIR=${NAME}_$(date +%s)
python3 - "$QD/$DEST" "$NAME" "$PR" "$NEED" "$PAIR" "$CMD" "$A/a171_pair2g.sh" "${PAIR_ENV:-}" <<'P'
import json, os, shlex, sys, time, uuid
d, name, pr, need, pair, cmd, helper, penv = sys.argv[1:]
os.makedirs(d, exist_ok=True)
pre = (penv + " ") if penv else ""
jobs = [(name + "_hold", f"{pre}bash {helper} partner {pair}"), (name, f"{pre}bash {helper} lead {pair} {shlex.quote(cmd)}")]
for i, (n, c) in enumerate(jobs):
    if i:
        time.sleep(1.1)                       # distinct epoch prefix -> partner sorts first
    jid = f"{int(time.time())}_{uuid.uuid4().hex[:8]}"
    job = {"id": jid, "cmd": c, "name": n, "gpus": 1, "priority": int(pr), "need_mb": int(need), "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "pair": pair}
    p = os.path.join(d, jid + ".json"); tmp = p + ".tmp"
    open(tmp, "w").write(json.dumps(job, indent=2)); os.rename(tmp, p)
    print(f"[a170] {os.path.basename(d)}/{jid}.json name={n} p={pr} need={need} pair={pair}")
P
