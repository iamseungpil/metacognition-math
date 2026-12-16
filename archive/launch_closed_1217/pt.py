import json,sys,os
E='/hdd_data/seungpil/scratch/eval'
for k in sys.argv[1:]:
    g=lambda t: json.load(open(f'{E}/f_{k}_{t}/summary.json')) if os.path.exists(f'{E}/f_{k}_{t}/summary.json') else None
    ts=[g(t) for t in ['aime24','aime25','aime26','hmmt25','hmmt26']]; h=g('hdev')
    te=[x['acc'] for x in ts if x]; print(f"{k}: hdev {h['acc'] if h else float('nan'):.3f} test {sum(te)/max(1,len(te)):.3f} ({len(te)} sets) w2r {sum(x['w2r'] for x in ts if x)} r2w {sum(x['r2w'] for x in ts if x)} tok {sum(x['tok_per_row'] for x in ts if x)/max(1,len(te)):.0f}")
