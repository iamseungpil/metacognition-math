# paired bootstrap with the canonical grader (mc.eval._acc = grade_math on full text), as in summary.json
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import json,sys,random,os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,os.environ.get('RLBT_REPO',_REPO))
from mc.eval import _acc
E=(_ROOT + '/scratch/eval')
def per(run):
    out={}
    for b in ['aime24','aime25','hmmt25']:
        p=f'{E}/{run}_{b}/texts.jsonl'
        rows=[json.loads(l) for l in open(p)]
        with ProcessPoolExecutor(int(os.environ.get("RLBT_CPU", 2))) as ex: fl=list(ex.map(_acc,rows,chunksize=16))
        d=defaultdict(list)
        for r,f in zip(rows,fl): d[r['problem_id']].append(f)
        for k,v in d.items(): out[(b,k)]=sum(v)/len(v)
    return out
C={}
def P(r):
    if r not in C: C[r]=per(r)
    return C[r]
def cmp(pairs,n=4000):
    by=defaultdict(list)   # one value per problem: the same problem at two steps is not two independent problems
    for a,b in pairs:
        A,B=P(a),P(b)
        for k in sorted(set(A)&set(B)): by[k].append(A[k]-B[k])
    diffs=[sum(v)/len(v) for v in by.values()]
    m=sum(diffs)/len(diffs); rnd=random.Random(0)
    bs=sorted(sum(diffs[rnd.randrange(len(diffs))] for _ in diffs)/len(diffs) for _ in range(n))
    return f'{100*m:+.1f} [{100*bs[int(.025*n)]:+.1f}, {100*bs[int(.975*n)]:+.1f}] n={len(diffs)}'
R='f_TdecayB0_s3_step20'
for b in ['rl_base','f_pairshr_s3_step92','f_pub_grpo_s3_step20','f_hedgeC_s3_step20','f_pub_rlsd_paper_s3_step20','f_pub_sdpo_ema_s3_step20','f_pub_rlrt_s3_step20']:
    print('main',b,cmp([(R,b)]))
for b in ['f_TdecayS_s3_step20','f_TdecayEB_s3_step20','f_hedgeC_s3_step20']:
    print('ctx',b,cmp([('f_TdecayB_s3_step20',b)]))
for v in ['TdecayB','TdecayBnoD','TdecayBU']:
    print('abl',v,cmp([(f'f_{v}_s3_step20','f_TdecayB0_s3_step20'),(f'f_{v}_s3_step40','f_TdecayB0_s3_step40')]))
print({r:round(sum(v.values())/len(v),4) for r,v in C.items()})
