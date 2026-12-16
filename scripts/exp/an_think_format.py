#!/usr/bin/env python3
"""생각 모드 답안의 형식 사전 확인 (GPU 없음, 12-16): 저장된 생각 모드 답안에서 «첫 시도 = 생각 블록 안 첫 박스» 규칙이 얼마나 성립하는지 센다.
  python3 scripts/exp/an_think_format.py LABEL=DIR_OR_JSONL [LABEL=... ] [--tok TOKENIZER_JSON]
  예) python3 scripts/exp/an_think_format.py q17=$RLBT_EVAL/f_q17k_base_aime25 q8=$RLBT_EVAL/f_q8k_base_aime25
입력: texts.jsonl(또는 그것이 든 폴더·shard*.jsonl 폴더). 줄마다 답안 글은 text / texts / response(s) 키에서 찾는다.
세는 것(답안 1개 = 1행):
  closed       생각을 닫았다(</think> 있음) — 닫지 못한 답안은 채점 0 이다
  box_in_think 생각 안에 박스가 있다 = RLBT 앞부분을 만들 수 있는 행 (없는 행은 RLBT 행에서 빠진다)
  box_only_ans 박스가 </think> 뒤에만 있다 = 첫 시도 없음(자를 자리 없음)
  no_box       박스가 어디에도 없다
  rest_frac    생각 안 첫 박스 뒤에 남은 생각의 비율(글자; --tok 을 주면 토큰) 중앙값 — 작으면 이어쓰기가 배울 구간이 짧다
  cand_before  생각 안 첫 박스(없으면 </think>) 앞에 «answer is / = 숫자» 꼴의 박스 없는 답 후보가 있는 행 — 많으면 박스 기준 자르기가 실제 첫 답보다 늦다"""
import glob
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
os.environ["MC_THINK"] = "1"
from mc.grade import boxed_spans, first_spans, think_part  # noqa: E402

CAND = re.compile(r"(?i)(?:answer|result|total|value)\s+(?:is|=|would be|should be)\s*\$?\\?\(?\s*-?\d|(?:so|thus|therefore|hence)[^.\n]{0,60}=\s*-?\d+(?:\.\d+)?\s*[.\n]")


def texts(path):
    fs = [path] if os.path.isfile(path) else sorted(glob.glob(path + "/texts.jsonl") or glob.glob(path + "/shard*.jsonl") or glob.glob(path + "/*.jsonl"))
    for f in fs:
        for ln in open(f, encoding="utf8"):
            r = json.loads(ln)
            for k in ("text", "texts", "response", "responses"):
                v = r.get(k)
                yield from ([v] if isinstance(v, str) else [x for x in v if isinstance(x, str)] if isinstance(v, list) else [])


def stats(ts, tok=None):
    n = len(ts); c = dict.fromkeys(("closed", "box_in_think", "box_only_ans", "no_box", "cand_before"), 0); rest = []   # noqa: E702
    for t in ts:
        th, fs, allb = think_part(t), first_spans(t), boxed_spans(t)
        c["closed"] += "</think>" in t; c["box_in_think"] += bool(fs); c["box_only_ans"] += bool(allb) and not fs; c["no_box"] += not allb   # noqa: E702
        head = th[:fs[0][1]] if fs else th
        c["cand_before"] += bool(CAND.search(head))
        if fs:
            ln = (lambda s: len(tok.encode(s).ids)) if tok else len
            rest.append(ln(th[fs[0][2]:]) / max(1, ln(th)))
    return {"n": n, **{k: round(v / max(1, n), 3) for k, v in c.items()}, "rest_frac": round(statistics.median(rest), 3) if rest else None}


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if "=" in a and not a.startswith("--")]
    if not args:
        sys.exit(__doc__)
    tok = None
    if "--tok" in sys.argv:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(sys.argv[sys.argv.index("--tok") + 1])
    print("label\tn\tclosed\tbox_in_think\tbox_only_ans\tno_box\tcand_before\trest_frac")
    for a in args:
        lab, path = a.split("=", 1)
        ts = list(texts(path))
        if ts and not any("</think>" in t or "<think>" in t for t in ts):
            print(f"[warn] {lab}: 생각 태그가 든 답안이 없다 — 생각 모드 출력이 맞는지 확인", file=sys.stderr)
        s = stats(ts, tok)
        print(lab, *[s[k] for k in ("n", "closed", "box_in_think", "box_only_ans", "no_box", "cand_before", "rest_frac")], sep="\t")
