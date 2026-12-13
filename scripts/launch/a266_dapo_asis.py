"""a266 (12-12) T1: problem list "DAPO as it is" -> /hdd_data/seungpil/scratch/data/std3200/dapo_asis.parquet (uid, problem, gold = clean_dapo columns).
One row per distinct raw prompt of the public DAPO-Math-17k file, in first-appearance order, minus the one prompt whose problem is the AIME 2026
problem (clean_dapo.overlap_flagged.json, set == aime26). No other filter.
  problem = a150 step 1 text (wrapper removed, whitespace normalised by a150's ws_norm) -> same text and uid as clean_dapo / gen_q4.
  gold    = the first-listed gold of the prompt in the raw file (7 prompts carry two golds, 100 raw rows each).
  uid     = md5(problem)[:12]; a later prompt whose normalised text equals an earlier row's gets md5(problem + "\\n#dup<k>")[:12] (k = 1, 2, ..),
            so uids stay unique and the earlier row keeps the clean_dapo uid.
Side files: dapo_asis.counts.json (numbers), dapo_asis.rows.parquet (uid, raw_rows, raw_items, golds = per-row raw frequency, for weighting later).
usage: CUDA_VISIBLE_DEVICES= /hdd_data/seungpil/envs/verl09/bin/python a266_dapo_asis.py [--tok]   (--tok: longest prompt in tokens for plain / base_boxed)"""
import collections, hashlib, json, os, re, sys  # noqa: E401
import pandas as pd

S = "/hdd_data/seungpil/scratch/data/std3200/"
RAW = "/hdd_data/seungpil/scratch/hf_home/hub/datasets--BytedTsinghua-SIA--DAPO-Math-17k/snapshots/65877096c24ffa7abc4e4fa5edb95cf3413a5674/data/dapo-math-17k.parquet"
HEAD = re.compile(r"^Solve the following math problem step by step\..*?\n\n", re.S)          # = a150_clean_dapo.py
TAIL = re.compile(r"\s*Remember to put your answer on its own line after \"Answer:\"\.?\s*$")


def ws_norm(s: str) -> str:   # = a150_clean_dapo.ws_norm
    s = s.replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    s = "\n".join(re.sub(r"[ \t]+", " ", ln).strip() for ln in s.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", s).strip()


raw = pd.read_parquet(RAW, columns=["prompt", "reward_model", "extra_info"])
raw["msg"] = [p[0]["content"] for p in raw["prompt"]]
raw["gold"] = [str(r["ground_truth"]).strip() for r in raw["reward_model"]]
raw["item"] = [e["index"] for e in raw["extra_info"]]
g = raw.groupby("msg", sort=False)
d = g.agg(raw_rows=("gold", "size"), raw_items=("item", "nunique"), golds=("gold", lambda x: list(dict.fromkeys(x)))).reset_index()
d = d.set_index("msg").loc[raw.msg.drop_duplicates()].reset_index()          # first-appearance order
assert HEAD.search(d.msg[0]) and all(HEAD.search(m) and TAIL.search(m) for m in d.msg)
d["problem"] = [ws_norm(TAIL.sub("", HEAD.sub("", m))) for m in d.msg]
d["gold"] = [x[0] for x in d.golds]
k = d.groupby("problem").cumcount()
d["uid"] = [hashlib.md5((p if j == 0 else f"{p}\n#dup{j}").encode()).hexdigest()[:12] for p, j in zip(d.problem, k)]
assert d.uid.is_unique
a26 = [e for e in json.load(open(S + "clean_dapo.overlap_flagged.json")) if e["set"] == "aime26"]
assert len(a26) == 1, a26
hit = d.problem.str.startswith(a26[0]["train"])
assert hit.sum() == 1, int(hit.sum())
drop = d[hit].iloc[0]
out = d[~hit].reset_index(drop=True)
out[["uid", "problem", "gold"]].to_parquet(S + "dapo_asis.parquet", index=False)
out[["uid", "raw_rows", "raw_items", "golds"]].to_parquet(S + "dapo_asis.rows.parquet", index=False)
gen = set()
for f in os.listdir(S + "gen_q4"):
    gen |= {json.loads(x)["uid"] for x in open(S + "gen_q4/" + f) if x.strip()}
c = dict(raw_rows=len(raw), raw_items=int(raw.item.nunique()), raw_rows_per_item=sorted(collections.Counter(raw.groupby("item").size()).items()),
         distinct_prompts=len(d), rows=len(out), dropped_aime26=dict(uid=drop.uid, raw_rows=int(drop.raw_rows), problem=drop.problem[:120]),
         raw_rows_per_prompt_hist={str(a): b for a, b in sorted(collections.Counter(d.raw_rows).items())},
         items_per_prompt_hist={str(a): b for a, b in sorted(collections.Counter(d.raw_items).items())},
         prompts_with_two_golds=[dict(uid=r.uid, golds=r.golds, kept=r.gold, raw_rows=int(r.raw_rows)) for r in out.itertuples() if len(r.golds) > 1],
         distinct_problem_text_ws_norm=int(out.problem.nunique()), rows_sharing_text_with_earlier_row=int((k[~hit] > 0).sum()),
         gen_q4_solutions_in_list=len(gen & set(out.uid)), gen_q4_solutions=len(gen),
         clean_dapo_in_list=int(pd.read_parquet(S + "clean_dapo.parquet").uid.isin(out.uid).sum()), max_problem_chars=int(out.problem.str.len().max()))
if "--tok" in sys.argv:
    sys.path.insert(0, "/home/ubuntu/seungpil/metacognition-math")
    from transformers import AutoTokenizer
    from mc import context as ctx
    tok = AutoTokenizer.from_pretrained("/hdd_data/seungpil/scratch/models/Qwen3-4B-Instruct-2507")
    for v in ("plain", "base_boxed"):
        os.environ["PROMPT_VARIANT"] = v   # render_chat_messages reads it (base_boxed -> enable_thinking=True; ignored by this template)
        n = [len(tok.encode(ctx.turn1_prompt(tok, p, v), add_special_tokens=False)) for p in out.problem]
        c[f"prompt_tokens_{v}"] = dict(max=max(n), p99=sorted(n)[int(.99 * len(n))], uid_max=out.uid[n.index(max(n))])
    os.environ["PROMPT_VARIANT"] = "base_boxed"
    m = ctx.build_math_prompt(out.problem[0], "base_boxed")
    c["template_ignores_enable_thinking"] = (tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=True)
                                             == tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                                             == tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True))
open(S + "dapo_asis.counts.json", "w").write(json.dumps(c, indent=1, ensure_ascii=False))
print(json.dumps(c, ensure_ascii=False))
