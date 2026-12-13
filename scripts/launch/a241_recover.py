"""a241: aggregate recovery (after a wrong first attempt) and keep (after a correct one) per model. usage: a241_recover.py OUT_DIR"""
import json, random, sys
from collections import defaultdict
from pathlib import Path


def rates(out, parts):
    by = defaultdict(list)
    for p in parts:
        for l in open(out / p / "texts.jsonl"):
            r = json.loads(l); by[r["uid"]].append(r)
    return {u: dict(acc=sum(x["final_correct"] for x in v) / len(v), revised=sum(bool(x["revised"]) for x in v) / len(v),
                    trunc=sum(bool(x["trunc"]) for x in v) / len(v), tok=sum(x["n_tok"] for x in v) / len(v)) for u, v in by.items()}


def pool(d, key="acc"):
    v = [x[key] for x in d.values()]; rng = random.Random(0)
    bs = sorted(sum(rng.choice(v) for _ in v) / len(v) for _ in range(10000))
    return dict(n=len(v), mean=round(sum(v) / len(v), 4), ci95=[round(bs[250], 4), round(bs[9750], 4)])


out = Path(sys.argv[1]); w, c = rates(out, ["wrong_67", "wrong_new"]), rates(out, ["right_67", "right_new"])
w67, c67 = rates(out, ["wrong_67"]), rates(out, ["right_67"])
s = dict(design="base model's stored first attempts, k=8, T=1.0, cap 20,480, seed 11; problem-level bootstrap",
         recover=pool(w), keep=pool(c), recover_67=pool(w67), keep_67=pool(c67),
         revised_after_wrong=pool(w, "revised"), trunc_after_wrong=pool(w, "trunc"), tok_after_wrong=round(sum(x["tok"] for x in w.values()) / len(w)),
         tok_after_right=round(sum(x["tok"] for x in c.values()) / len(c)),
         per_set={k: dict(recover=pool({u: x for u, x in w.items() if u.startswith(k)}), keep=pool({u: x for u, x in c.items() if u.startswith(k)}))
                  for k in ("aime24", "aime25", "hmmt25", "aime26", "hmmt26")})
(out / "summary.json").write_text(json.dumps(s, indent=1)); print(json.dumps({k: s[k] for k in ("recover", "keep", "recover_67", "revised_after_wrong")}))
