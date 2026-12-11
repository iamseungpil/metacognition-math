import json,os,sys,functools,collections
sys.path.insert(0,'/home/ubuntu/seungpil/metacognition-math')
from mc.grade import boxed_spans, grade_answer
E='/hdd_data/seungpil/scratch/eval'; sets=['aime24','aime25','aime26','hmmt25','hmmt26']
@functools.lru_cache(maxsize=None)
def g(a,b):
    try: return bool(grade_answer(a,b))
    except Exception: return False
def rep(t):
    L=[l.strip() for l in t.split('\n') if len(l.strip())>30]
    return 0 if not L else 1-len(set(L))/len(L)
def load(k):
    R=[]
    for s in sets:
        f=f'{E}/f_{k}_{s}/texts.jsonl'
        if not os.path.exists(f): continue
        for l in open(f):
            r=json.loads(l); t=r['text']; sp=boxed_spans(t); n=r['n_tok']; gold=str(r['gold'])
            d=dict(p=(s,r['group_id']),tok=n,nobox=not sp,cap=n>=20000,rep=rep(t))
            if sp:
                d.update(first=g(sp[0][0],gold),fin=g(sp[-1][0],gold),pre=sp[0][1]/len(t)*n,post=(1-sp[0][2]/len(t))*n,chg=sp[0][0].strip()!=sp[-1][0].strip(),nb=len(sp))
            else: d.update(first=False,fin=False,pre=n,post=0,chg=False,nb=0)
            R.append(d)
    return R
def m(R,k): return sum(x[k] for x in R)/max(1,len(R))
print('run                              n   fin first nobox cap20k  pre   post  chg  rep>.3 | acc if tok<10k / 10-18k / >18k (share)')
D={}
for k in sys.argv[1:]:
    R=load(k); D[k]=R
    if not R: print(k,'none'); continue
    b=[[x for x in R if x['tok']<10000],[x for x in R if 10000<=x['tok']<18000],[x for x in R if x['tok']>=18000]]
    print(f"{k[:32]:32s} {len(R):4d} {m(R,'fin'):.3f} {m(R,'first'):.3f} {m(R,'nobox'):.3f} {m(R,'cap'):.3f} {m(R,'pre'):6.0f} {m(R,'post'):5.0f} {m(R,'chg'):.3f} {sum(x['rep']>.3 for x in R)/len(R):.3f} | "+' / '.join(f"{m(x,'fin'):.2f}({len(x)/len(R):.2f})" for x in b))
