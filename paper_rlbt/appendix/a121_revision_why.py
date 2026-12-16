# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a121_revision_why.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""a121 (10-28): 되짚기가 왜 줄었나 — 시험 답안(eval/<run>_<bench>/texts.jsonl)을 첫 답 정오 × 자신 없음(hedge)으로 나눠
되짚기 비율·고침 비율·첫 답 뒤 길이·재확인 말 비율을 비교. usage: python a121_revision_why.py RUN [RUN ...]"""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import json, re, sys
from concurrent.futures import ProcessPoolExecutor
import os; sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO))
from mc.grade import grade_answer, revision_zone  # noqa: E402

E = (_ROOT + "/scratch/eval")
HEDGE = re.compile(r"\b(perhaps|maybe|likely|probably|guess|i think|might be|not sure|unclear|seems|plausible|possibly)\b", re.I)
CHECK = re.compile(r"\b(wait|let me (re)?check|verify|double[- ]check|re-?examine|let's check|recheck)\b", re.I)


def row(r):
    t = str(r.get("text") or ""); z = revision_zone(t); b = t.find("\\boxed")
    if z is None or b < 0:
        return None
    fc = bool(grade_answer(z["first_answer"], str(r.get("gold") or "")))
    lc = bool(grade_answer(z["last_answer"], str(r.get("gold") or ""))) if z["revised"] else fc
    after = t[b:]
    return dict(fc=fc, lc=lc, rev=bool(z["revised"]), hedge=bool(HEDGE.search(t[max(0, b - 300):b])),
                check=bool(CHECK.search(after)), after=len(after))


def stats(rs):
    f = lambda xs, p: (sum(map(p, xs)) / len(xs), len(xs)) if xs else (float("nan"), 0)
    W = [r for r in rs if not r["fc"]]; R = [r for r in rs if r["fc"]]
    out = {"first_acc": f(rs, lambda r: r["fc"]), "rev|W": f(W, lambda r: r["rev"]), "fix|W": f(W, lambda r: r["lc"]),
           "rev|R": f(R, lambda r: r["rev"]), "break|R": f(R, lambda r: not r["lc"]), "hedge|W": f(W, lambda r: r["hedge"]),
           "hedge|R": f(R, lambda r: r["hedge"]), "rev|W,hedge": f([r for r in W if r["hedge"]], lambda r: r["rev"]),
           "rev|W,nohedge": f([r for r in W if not r["hedge"]], lambda r: r["rev"]), "check|W": f(W, lambda r: r["check"]),
           "after_chars|W": (sum(r["after"] for r in W) / max(1, len(W)), len(W))}
    return out


if __name__ == "__main__":
    for run in sys.argv[1:]:
        rows = []
        for b in ("aime24", "aime25", "hmmt25"):
            try:
                rows += [json.loads(l) for l in open(f"{E}/{run}_{b}/texts.jsonl")]
            except FileNotFoundError:
                pass
        with ProcessPoolExecutor(16) as ex:
            rs = [x for x in ex.map(row, rows, chunksize=32) if x]
        s = stats(rs)
        print(run, len(rs), " ".join(f"{k}={v:.3f}(n{n})" if k != "after_chars|W" else f"{k}={v:.0f}" for k, (v, n) in s.items()), flush=True)
