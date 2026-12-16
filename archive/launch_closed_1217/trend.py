import re,sys
t=open(sys.argv[1],errors='ignore').read(); rows={}
for m in re.finditer(r'training/global_step:(\d+)',t):
    s=int(m.group(1)); seg=t[max(0,m.start()-6000):m.end()+6000]
    g=lambda k:(re.search(k+r':([-0-9.e]+)',seg) or [0,'nan'])[1]
    rows[s]=(g('critic/rewards/mean'),g('response_length/mean'),g('response_length/clip_ratio'))
for a,b in ((1,5),(6,10),(11,15),(16,20),(21,25),(26,30),(31,40),(41,60),(61,100)):
    v=[rows[s] for s in range(a,b+1) if s in rows]
    if v: print(f'steps {a}-{b}: reward {sum(float(x[0]) for x in v)/len(v):.3f} len {sum(float(x[1]) for x in v)/len(v):.0f} clip {sum(float(x[2]) for x in v)/len(v):.3f}')
