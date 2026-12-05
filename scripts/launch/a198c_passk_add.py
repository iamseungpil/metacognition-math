r"""a198c (11-09): add SDPO (step 20, chosen step) and Pair-SFT (step 92) to passk_tok.json with the a198 grader and estimator, so
fig_converge (b) can show every method of Table 1. Output renamed to passk_tok.json (superset of a198)."""
import json, sys
sys.path.insert(0, "/home/ubuntu/seungpil/metacognition-math")
import numpy as np
from math import comb
from concurrent.futures import ProcessPoolExecutor
from mc.eval import _acc
E = "/hdd_data/seungpil/scratch/eval"; BM = ("aime24", "aime25", "hmmt25")
D = "/home/ubuntu/seungpil/metacognition-math/paper/figures/data_1105/"
ADD = {"sdpo": "f_pub_sdpo_ema_s3_step20", "pair": "f_pairshr_s3_step92"}
new = json.load(open(D + "passk_tok.json"))
for key, d in ADD.items():
    raw = []
    for b in BM:
        for ln in open(f"{E}/{d}_{b}/texts.jsonl"):
            r = json.loads(ln); raw.append((f"{b}:{r['problem_id']}", dict(text=r["text"], gold=str(r["gold"]), n_tok=int(r["n_tok"]))))
    with ProcessPoolExecutor(16) as ex: flags = list(ex.map(_acc, [x for _, x in raw], chunksize=32))
    P = {}
    for (p, x), f in zip(raw, flags): P.setdefault(p, []).append((bool(f), x["n_tok"]))
    pk = []
    for k in range(1, 17):
        s = [1.0 - comb(len(r) - sum(a for a, _ in r), k) / comb(len(r), k) if len(r) - sum(a for a, _ in r) >= k else 1.0 for r in P.values()]
        pk.append(float(np.mean(s)))
    tok = float(np.mean([np.mean([t for _, t in r]) for r in P.values()]))
    new[key] = dict(dir=d, **{"pass": pk, "tok": tok}); print(key, len(P), round(pk[0], 4), round(pk[-1], 4), round(tok), flush=True)
new["_doc"] += " a198c (11-09) adds sdpo (step 20) and pair (Pair-SFT step 92) with the same grader."
json.dump(new, open(D + "passk_tok_a198c.json", "w"), indent=1)
