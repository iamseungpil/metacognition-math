#!/bin/bash
# a229 (11-25): at 21:00 keep only GPU 7. Pending jobs (except TdecayB0r evals) and running jobs on GPUs 0-6 -> queue/held_1125_gpu7only/ (json kept
# for resubmission), then their process groups get TERM. Only our own queue jobs are touched.
Q=/hdd_data/seungpil/queue; H=$Q/held_1125_gpu7only; mkdir -p $H
until [ "$(date +%H%M)" -ge 2100 ]; do sleep 30; done
python3 - <<'PY'
import json,glob,os,signal,shutil,time
Q='/hdd_data/seungpil/queue'; H=Q+'/held_1125_gpu7only'
for f in glob.glob(Q+'/pending/*.json'):
    j=json.load(open(f))
    if 'TdecayB0r' in j['name']: continue
    shutil.move(f,H); print('held pending',j['name'])
pg=[]
for f in glob.glob(Q+'/running/*.json'):
    j=json.load(open(f))
    if j.get('assigned_gpu')==7: continue
    shutil.move(f,H); pg.append((j['name'],j.get('pid'))); print('held running',j['name'],'gpu',j.get('assigned_gpu'))
for n,p in pg:
    try: os.killpg(p,signal.SIGTERM)
    except Exception as e: print('kill failed',n,e)
PY
echo "$(date +%m-%d\ %H:%M) release done"; sleep 90; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' '
