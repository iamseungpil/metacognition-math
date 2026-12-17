"""Numbers that decide whether a thinking model can be trained with RLBT (called by size_check.sh). usage: size_report.py CHECK_DIR MODEL"""
import glob, json, os, statistics as st, sys  # noqa: E401
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2])); os.environ["MC_THINK"] = "1"
import pandas as pd  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from mc.grade import answer_part, boxed_answer, first_spans, grade_answer  # noqa: E402

d, tok = Path(sys.argv[1]), AutoTokenizer.from_pretrained(sys.argv[2])
pct = lambda v: f"{100 * sum(v) / max(1, len(v)):.1f}%"   # noqa: E731
n_tok = lambda s: len(tok.encode(s, add_special_tokens=False))   # noqa: E731
first = [json.loads(x) for f in glob.glob(f"{d}/gen_base_boxed/*.jsonl") for x in open(f)]
t = [r["texts"][0] for r in first]
print(f"whole solutions {len(t)}: start with <think> {pct([x.startswith('<think>' + chr(10)) for x in t])}, close it {pct(['</think>' in x for x in t])}, box inside {pct([bool(first_spans(x)) for x in t])}, "
      f"right {pct([bool(grade_answer(boxed_answer(answer_part(x)) or '', str(r['gold']))) for x, r in zip(t, first)])}, median tokens {st.median(r['n_tok'][0] for r in first):.0f}")
rows = pd.read_parquet(d / "rows_base_boxed.parquet"); ei = list(rows.extra_info)
print(f"first attempts {len(ei)}: with a <think> mark {sum('think>' in e['prefix'] for e in ei)} (must be 0), thinking flag {pct([bool(e['think']) for e in ei])}, wrong {pct([bool(e['first_wrong']) for e in ei])}, median tokens {st.median(n_tok(e['prefix']) for e in ei):.0f}")
by = {}
for x in open(d / "cont" / "texts.jsonl"):
    r = json.loads(x); by.setdefault(r["pid"], []).append(r)
c = [r for v in by.values() for r in v]; win = [n_tok(r["text"].split("</think>")[0]) for r in c]
sel = {r["pid"]: r for r in json.load(open(d / "cont" / "selection.json"))}
ok = {p: [bool(r["final_correct"]) for r in v] for p, v in by.items()}
print(f"continuations {len(c)}: close </think> {pct(['</think>' in r['text'] for r in c])}, tokens the teacher sees median {st.median(win):.0f} / mean {st.mean(win):.0f}, under 16 tokens {pct([w < 16 for w in win])}, new box inside {pct([bool(r['reopen']) for r in c])}, answer changed {pct([bool(r['revised']) for r in c])}")
print(f"groups {len(ok)}: right and wrong mixed {pct([0 < sum(v) < len(v) for v in ok.values()])} (GRPO learns only from these); after a wrong first attempt right {pct([x for p, v in ok.items() if not sel[p]['first_correct'] for x in v])}, after a right one {pct([x for p, v in ok.items() if sel[p]['first_correct'] for x in v])}")
