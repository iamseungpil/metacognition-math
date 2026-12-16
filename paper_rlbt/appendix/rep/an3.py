# [paper_rlbt] copy of /hdd_data/seungpil/tmp/rep/an3.py (2026-11-09); only path lines differ (tests/check_copies.py).
exec(open('an.py').read().split("def draws")[0])
from datasets import load_dataset
import zlib, hashlib
def ovl_norm(s):
    s=s.lower().replace("\\dfrac","\\frac")
    for t in ("\\displaystyle","\\left","\\right","\\,","\;","\\!","\\ ","$"): s=s.replace(t,"")
    return re.sub(r"\s+","",s)
def shg(s,n=13):
    t=ovl_norm(s)
    return {t[i:i+n] for i in range(max(1,len(t)-n+1))}
EV={"aime24":("HuggingFaceH4/aime_2024","train"),"aime25":("math-ai/aime25","test"),"hmmt25":("MathArena/hmmt_feb_2025","train"),"math500":("HuggingFaceH4/MATH-500","test")}
ev={}
for k,(i,s) in EV.items():
    ds=load_dataset(i,split=s); ev[k]=[(r.get("problem") or r.get("question"),str(r["answer"])) for r in ds]; print(k,len(ev[k]))
# training problems: per problem_idx
prob={}
for e in d.extra_info: prob[e['problem_idx']]=(e['problem'],str(e['gold']))
hp=sorted({PI[u] for u in heavy}); print("heavy problems",len(hp))
allp=sorted(prob)
def check(pids,label):
    for k,v in ev.items():
        eh={hashlib.md5(ovl_norm(p).encode()).hexdigest() for p,_ in v}
        ex=0;mx=0;mxj=(None,)
        sg=[shg(p) for p,_ in v]
        samegold=0
        for pid in pids:
            t,g=prob[pid]
            if hashlib.md5(ovl_norm(t).encode()).hexdigest() in eh: ex+=1
            a=shg(t)
            for j,b in enumerate(sg):
                jj=len(a&b)/len(a|b)
                if jj>mx: mx=jj
                contain=len(a&b)/max(1,len(b))
                if jj>=.5 or contain>=.9: print("FLAG",label,k,pid,j,jj,contain)
            samegold+=sum(1 for _,gg in v if gg==g)
        print(label,k,"n_train",len(pids),"exact_hash",ex,"maxJ %.3f"%mx)
check(hp,"heavy"); check(allp,"all")
