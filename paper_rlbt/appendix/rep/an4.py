# [paper_rlbt] copy of /hdd_data/seungpil/tmp/rep/an4.py (2026-11-09); only path lines differ (tests/check_copies.py).
import pandas as pd, numpy as np, warnings; warnings.filterwarnings("ignore")
for k in "BG":
    df=pd.read_pickle(f"rec_{k}.pkl"); h=df[df.cls=='heavy'].copy()
    print("=====",k,"heavy groups",len(h))
    for lo,hi in ((1,1),(2,5),(6,10),(11,99)):
        x=h[(h.visit>=lo)&(h.visit<=hi)]
        print(f"visit {lo}-{hi}: n={len(x)} acc={x.acc.mean():.3f} all-correct={np.mean(x.acc==1):.3f} all-wrong={np.mean(x.acc==0):.3f} len={x.len.mean():.0f} trunc={x.trunc.mean():.3f} pj={x.pj.mean():.3f} distinct={x.distinct.mean():.3f} prevsim={x.prevsim.mean():.3f}")
    # row FE + step FE regression on visit
    for y in ['acc','len','trunc','pj','distinct']:
        z=h.dropna(subset=[y]).copy()
        z=z[z.groupby('uid').uid.transform('size')>=2]
        # demean by row and by step (two-way, iterate)
        v=z[y].astype(float).values; X=z.visit.astype(float).values
        for _ in range(30):
            for key in ('uid','step'):
                g=z[key].values
                v=v-pd.Series(v).groupby(g).transform('mean').values+0
                X=X-pd.Series(X).groupby(g).transform('mean').values
        b=(X*v).sum()/(X*X).sum(); se=np.sqrt(((v-b*X)**2).sum()/(len(v)-2)/(X*X).sum())
        print(f"  two-way FE slope of {y} per extra visit: {b:+.4f} (se {se:.4f}) mean {z[y].mean():.3f}")
# per-step training stats by class, window, B vs G
for k in "BG":
    df=pd.read_pickle(f"rec_{k}.pkl")
    df['w']=pd.cut(df.step,[0,10,20,30,40,50,60,70,100])
    t=df.groupby('w').apply(lambda x: pd.Series(dict(trunc_w=np.average(x.trunc,weights=x.n),len_w=np.average(x.len,weights=x.n),acc_w=np.average(x.acc,weights=x.n))))
    print(k); print(t.round(3))
