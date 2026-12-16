import json, os, sys, math, functools
sys.path.insert(0,'/home/ubuntu/seungpil/metacognition-math')
from mc.grade import boxed_spans, grade_answer
from mc.probe import committed_first_box
E='/hdd_data/seungpil/scratch/eval'; sets=['aime24','aime25','aime26','hmmt25','hmmt26']
@functools.lru_cache(maxsize=None)
def g(a,b):
    try: return bool(grade_answer(a,b))
    except Exception: return False
def load(run,step):
    P={}
    for s in sets:
        f=f'{E}/f_{run}_step{step}_{s}/texts.jsonl'
        if not os.path.exists(f): continue
        for l in open(f):
            r=json.loads(l); t=r['text']; sp=boxed_spans(t)
            d=P.setdefault((s,r['group_id']),dict(n=0,first=0,fin=0,pre=0,tok=0,com=0,nb=0))
            d['n']+=1; d['tok']+=r['n_tok']
            if sp:
                a,st,en=sp[0]; d['first']+=g(a,str(r['gold'])); d['fin']+=g(sp[-1][0],str(r['gold'])); d['pre']+=st/max(1,len(t))*r['n_tok']; d['nb']+=1
                d['com']+=bool(committed_first_box(t))
            else: d['pre']+=r['n_tok']
    return P
def agg(P):
    n=sum(d['n'] for d in P.values()); return {k:sum(d[k] for d in P.values())/n for k in ('first','fin','pre','tok','com')}
def corr(x,y):
    n=len(x); mx=sum(x)/n; my=sum(y)/n; sxx=sum((a-mx)**2 for a in x); syy=sum((b-my)**2 for b in y); sxy=sum((a-mx)*(b-my) for a,b in zip(x,y))
    b=sxy/max(sxx,1e-12); return sxy/math.sqrt(max(sxx*syy,1e-12)), b, my-b*mx
run=sys.argv[1]; A=int(sys.argv[2]); B=int(sys.argv[3])
PA,PB=load(run,A),load(run,B)
print(run,A,{k:round(v,3) for k,v in agg(PA).items()}); print(run,B,{k:round(v,3) for k,v in agg(PB).items()})
ks=[k for k in PA if k in PB]
dx=[math.log(PB[k]['pre']/PB[k]['n']+1)-math.log(PA[k]['pre']/PA[k]['n']+1) for k in ks]
dy=[PB[k]['first']/PB[k]['n']-PA[k]['first']/PA[k]['n'] for k in ks]
r,b,a=corr(dx,dy); print(f'problems={len(ks)} mean d_first={sum(dy)/len(dy):+.3f} mean dlogpre={sum(dx)/len(dx):+.3f} corr={r:+.2f} slope={b:+.3f} intercept(d_first at equal length)={a:+.3f}')
# who loses: split problems by first-acc at A
import random
for lo,hi,name in ((0,.2,'hard(<.2)'),(.2,.8,'mid'),(.8,1.01,'easy(>=.8)')):
    sel=[k for k in ks if lo<=PA[k]['first']/PA[k]['n']<hi]
    if sel: print(f'  {name:10s} n={len(sel):3d} d_first={sum(PB[k]["first"]/PB[k]["n"]-PA[k]["first"]/PA[k]["n"] for k in sel)/len(sel):+.3f} d_fin={sum(PB[k]["fin"]/PB[k]["n"]-PA[k]["fin"]/PA[k]["n"] for k in sel)/len(sel):+.3f} pre {sum(PA[k]["pre"]/PA[k]["n"] for k in sel)/len(sel):.0f}->{sum(PB[k]["pre"]/PB[k]["n"] for k in sel)/len(sel):.0f}')
# problem-bootstrap CI of final-acc difference
rng=random.Random(0); d=[PB[k]['fin']/PB[k]['n']-PA[k]['fin']/PA[k]['n'] for k in ks]; bs=sorted(sum(rng.choice(d) for _ in d)/len(d) for _ in range(2000))
print(f'  d_final={sum(d)/len(d):+.3f} problem-bootstrap 95% CI [{bs[50]:+.3f},{bs[1949]:+.3f}]')
