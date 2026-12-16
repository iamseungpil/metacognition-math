# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a107_route_data.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""a107 (10-23): route_blind 열 — PFX_TEACHER_CTX=route 의 행별 선생님 문맥 선택.

route_blind[row] = 같은 문제의 풀 롤아웃 4개의 최종 답(final_answer) 중 >= 3 개가 행의 첫 답(extra_info.first_answer)과
동치가 아님(mc.grade.answers_equivalent_loose; 답 없음/빈 문자열 = 다름). 곧 «첫 답이 풀의 다수와 갈림» → 눈 가린 선생님(blind)에게 맡기고,
나머지는 doubt 문맥. 풀 롤아웃 ↔ 학습 행은 extra_info.problem_uid == pool uid 로 잇는다(풀당 문제 4행).
열은 extra_info 안에만 둔다: 트레이너의 `col()` 이 flat 컬럼이 없으면 extra_info 로 폴백하고(prefix·problem_uid 와 같은 길),
flat 과 extra_info 가 둘 다 있으면 서로 같아야 해서 중복은 위험만 는다.
CPU 전용. 사용: python a107_route_data.py [--src PARQUET] [--out PARQUET] [--field final_answer]"""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import argparse
import glob
import json
import sys
from collections import defaultdict

import pandas as pd

import os; sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO))
from mc.grade import answers_equivalent_loose  # noqa: E402

D = (_ROOT + "/scratch/data/")


def differs(first: str, other) -> bool:
    return not (isinstance(other, str) and other.strip() and answers_equivalent_loose(first, other))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=D + "mc_pfx_commit_dapo_screen_plain_le6000.parquet")
    ap.add_argument("--out", default=D + "mc_pfx_commit_dapo_screen_plain_le6000_route.parquet")
    ap.add_argument("--field", default="final_answer", choices=("final_answer", "first_answer"))
    ap.add_argument("--pool", default=D + "dapo_pool_*.texts.jsonl")
    a = ap.parse_args()
    pool = defaultdict(list)
    for f in sorted(glob.glob(a.pool)):
        for line in open(f):
            d = json.loads(line)
            pool[d["uid"]].append(d.get(a.field))
    assert pool and all(len(v) == 4 for v in pool.values()), "풀: 문제당 롤아웃 4개가 아니다"
    df = pd.read_parquet(a.src)
    eis, out, cache = [dict(e) for e in df["extra_info"]], [], {}
    for e in eis:
        k = (e["problem_uid"], e["first_answer"])
        if k not in cache:
            ans = pool[e["problem_uid"]]                      # KeyError = 풀에 없는 문제 → 즉사
            cache[k] = sum(differs(e["first_answer"], x) for x in ans) >= 3
        e["route_blind"] = cache[k]
        out.append(cache[k])
    df["extra_info"] = eis
    df.to_parquet(a.out)
    print(f"rows={len(df)} route_blind={sum(out)} share={sum(out) / len(out):.4f} field={a.field} -> {a.out}")
    chk = pd.read_parquet(a.out)
    assert list(chk.columns) == list(df.columns) and [bool(e["route_blind"]) for e in chk["extra_info"]] == out


if __name__ == "__main__":
    main()
