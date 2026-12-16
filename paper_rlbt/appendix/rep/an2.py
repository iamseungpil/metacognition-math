# [paper_rlbt] copy of /hdd_data/seungpil/tmp/rep/an2.py (2026-11-09); only path lines differ (tests/check_copies.py).
exec(open('an.py').read().split("def draws")[0])
import random, math
def sh(t,n=5):
    w=re.findall(r"\S+",t); 
    return {hash(tuple(w[i:i+n])) for i in range(max(1,len(w)-n+1))}
def jac(a,b): return len(a&b)/max(1,len(a|b))
def group(rows):
    g=collections.defaultdict(list)
    for r in rows: g[(r['step'],r['uid'])].append(r)
    return g
res={}
for k in "BG":
    g=group(runs[k])
    visits=collections.defaultdict(list)  # uid -> list of (step, rows)
    for (s,u),rs in sorted(g.items()): visits[u].append((s,rs))
    recs=[]
    for u,vs in visits.items():
        for vi,(s,rs) in enumerate(vs,1):
            texts=[r['text'] for r in rs]
            S=[sh(t) for t in texts]
            pj=[jac(a,b) for a,b in itertools.combinations(S,2)]
            prev=None
            if vi>1:
                pS=[sh(r['text']) for r in vs[vi-2][1]]
                prev=np.mean([max(jac(a,b) for b in pS) for a in S])
            recs.append(dict(uid=u,cls=cls(u),visit=vi,step=s,n=len(rs),acc=np.mean([r['gold_correct'] for r in rs]),
              reward=np.mean([r['r'] for r in rs]),len=np.mean([len(t) for t in texts]),trunc=np.mean([r['trunc'] for r in rs]),
              pj=np.mean(pj) if pj else np.nan,distinct=len({hashlib.md5(t[:2000].encode()).hexdigest() for t in texts})/len(texts),
              prevsim=prev, nvis=len(vs)))
    res[k]=pd.DataFrame(recs)
    import os; res[k].to_pickle(f"{os.environ.get('RLBT_OUT_DIR', _ROOT + '/tmp/rep')}/rec_{k}.pkl")
df=res["B"]
def vb(v): return '1' if v==1 else ('2-5' if v<=5 else '6+')
for k in "BG":
    df=res[k]; df['vb']=df.visit.map(vb); df['sw']=pd.cut(df.step,[0,20,40,70],labels=['1-20','21-40','41+'])
    print("=====",k)
    print(df.groupby(['cls','vb']).agg(n=('acc','size'),acc=('acc','mean'),len=('len','mean'),trunc=('trunc','mean'),pj=('pj','mean'),distinct=('distinct','mean'),prevsim=('prevsim','mean')).round(3))
    print(df.groupby(['cls','sw']).agg(n=('acc','size'),acc=('acc','mean'),len=('len','mean'),trunc=('trunc','mean'),pj=('pj','mean'),distinct=('distinct','mean')).round(3))
