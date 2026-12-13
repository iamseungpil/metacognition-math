#!/bin/bash
# a231 (11-26, user's word): at 07:00 stop all our queue jobs; jsons go to queue/held_1126 (no requeue). Checkpoints/eval outputs stay on disk.
Q=/hdd_data/seungpil/queue; H=$Q/held_1126; mkdir -p $H
sleep $(( $(date -d "07:00" +%s) - $(date +%s) ))
mv $Q/pending/*.json $H/ 2>/dev/null
for f in $Q/running/*.json; do [ -e "$f" ] || continue
  p=$(python3 -c "import json;d=json.load(open('$f'));print(d.get('pid') or '')"); n=$(python3 -c "import json;print(json.load(open('$f')).get('name'))")
  echo "$(date +%H:%M) stop $n pid $p"; [ -n "$p" ] && kill -TERM -- -$p
done
sleep 120; mv $Q/pending/*.json $H/ 2>/dev/null
echo "$(date +%H:%M) done; running left: $(ls $Q/running | wc -l)"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ';'
