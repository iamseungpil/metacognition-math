"""a266 (12-12) screening rows: every wrong-first row of the problems that already have 4 stored first attempts (std3200/gen_q4, our prompt),
cut after the first answer as in a266_probe.py (first_cut, prompt + prefix <= 9,000 tokens). Purpose: count how many rows give a mixed group
(8 continuations, some right, some wrong) = the rows from which RLBT's reward part can learn. Output: NP parts
<probe_1212_screen>/p<i>/A/rows.parquet (columns of a266_probe.py rows) for a266_probe.py gen2/summ with A266_OUT=<...>/p<i>/.
usage: a266_screen_rows.py [--parts 2] [--all_rows]   (CPU; --all_rows also keeps right-first rows)"""
import argparse, glob, json, os, sys
sys.path.insert(0, "/home/ubuntu/seungpil/metacognition-math"); sys.path.insert(0, "/home/ubuntu/seungpil/metacognition-math/scripts/launch")
import pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--parts", type=int, default=2); ap.add_argument("--all_rows", action="store_true"); a = ap.parse_args()
os.environ["PROMPT_VARIANT"] = "plain"
import a266_probe as P
from transformers import AutoTokenizer
from mc.grade import grade_answer, parse_options
D = "/hdd_data/seungpil/scratch/"; S = D + "data/std3200/"; O = D + "analysis/probe_1212_screen/"
tok = AutoTokenizer.from_pretrained(P.model("A"))
pl = pd.read_parquet(S + "dapo_asis.parquet")[["uid", "problem", "gold"]]; pl["gold"] = pl.gold.astype(str)
probe = {str(r["uid"]) for r in json.load(open(D + "eval/probe_commit_selection.json"))}; val = set(pd.read_parquet(D + "data/math_val_plain.parquet")["problem"].astype(str))
pl = pl[~(pl.uid.isin(probe) | pl.problem.isin(val))]; info = {r.uid: r for r in pl.itertuples()}
rows, stat = [], dict(problems=0, attempts=0, no_cut=0, too_long=0, right_first=0, wrong_first=0)
for f in sorted(glob.glob(S + "gen_q4/*.jsonl")):
    for g in P.jl(f):
        r = info.get(g["uid"])
        if r is None:
            continue
        stat["problems"] += 1; prompt = P.render("A", tok, r.problem)
        for j, t in enumerate(g["texts"][:4]):
            stat["attempts"] += 1; pfx, ans, k = P.first_cut(t, tok)
            if pfx is None:
                stat["no_cut"] += 1; continue
            if len(tok.encode(prompt + pfx, add_special_tokens=False)) > P.MAXP:
                stat["too_long"] += 1; continue
            fr = bool(grade_answer(ans, r.gold, parse_options(r.problem))); stat["right_first" if fr else "wrong_first"] += 1
            if fr and not a.all_rows:
                continue
            rows.append(dict(uid=r.uid, problem=r.problem, gold=r.gold, attempt=j, box_k=k, prefix=pfx, first_answer=ans, first_right=fr, prompt=prompt))
R = pd.DataFrame(rows).sample(frac=1.0, random_state=20261212).reset_index(drop=True); R.insert(0, "rid", range(len(R)))
for i in range(a.parts):
    d = f"{O}p{i}/A/"; os.makedirs(d, exist_ok=True); part = R.iloc[i::a.parts].reset_index(drop=True)
    part.to_parquet(d + "rows.parquet", index=False); open(d + "rows.parquet.done", "w").write(json.dumps(dict(stage="rows", arm="A", part=i, rows=len(part))) + "\n")
stat.update(rows=len(R), parts=a.parts, problems_with_wrong_first_row=int(R[~R.first_right].uid.nunique()))
open(O + "rows_stat.json", "w").write(json.dumps(stat, indent=1)); print(json.dumps(stat))
