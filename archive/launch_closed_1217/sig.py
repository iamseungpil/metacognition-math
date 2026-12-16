import json,os,sys,random,math,collections
sys.path.insert(0,'/home/ubuntu/seungpil/metacognition-math')
E='/hdd_data/seungpil/scratch/eval'; sets=sys.argv[1].split(',')
from mc.grade import grade_answer
import functools
@functools.lru_cache(maxsize=None)
def g(a,b):
    try: return bool(grade_answer(a,b))
    except Exception: return False
def load(k):
    P=collections.defaultdict(list)
    for s in sets:
        f=f'{E}/f_{k}_{s}/texts.jsonl'
        if not os.path.exists(f): return None
        for l in open(f):
            r=json.loads(l); P[(s,r['group_id'])].append(g(str(r.get('final_answer')),str(r['gold'])))
    return P
def mean(P): return sum(sum(v)/len(v) for v in P.values())/len(P)
def se_samp(P): return math.sqrt(sum((lambda p,n:p*(1-p)/n)(sum(v)/len(v),len(v)) for v in P.values()))/len(P)
ref=sys.argv[2]; R=load(ref); print(f'{ref}: {mean(R):.3f} sampling SE {se_samp(R):.3f} problems {len(R)}')
rng=random.Random(0)
for k in sys.argv[3:]:
    P=load(k)
    if P is None: print(k,'missing'); continue
    ks=[x for x in P if x in R]; d=[sum(P[x])/len(P[x])-sum(R[x])/len(R[x]) for x in ks]
    bs=sorted(sum(rng.choice(d) for _ in d)/len(d) for _ in range(4000))
    print(f'{k}: {mean(P):.3f} (samp SE {se_samp(P):.3f}); minus ref {sum(d)/len(d):+.3f} [{bs[100]:+.3f},{bs[3899]:+.3f}]; wins {sum(x>.1 for x in d)} losses {sum(x<-.1 for x in d)}')
