# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a109_long_data.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""a109 (10-24): 긴 앞부분(첫 박스가 6000 < 프롬프트+앞부분 토큰 <= 9000) 을 학습 데이터에 더한 판 — GPU 생성 없이 기존 파일만 쓴다.
원 데이터 mc_pfx_commit_dapo_screen_plain_le6000 은 dapo_pfx_{0..11}(앞부분 5,832행, 풀 롤아웃 max_tokens 8192 이라 프롬프트+앞부분 최대 8,595 토큰) 전부를
이미 k8 거르기(eval/dapo_screen_{h})까지 마쳤고, a75_model2.weights 가 L <= MAXP(6000) 로만 잘랐다. 여기서는 같은 weights 코드를 maxp=9000 으로 다시 돈다
(무게·정보 있는 부류 EPS·succ/fail_bank 모두 같은 코드 → 합집합 위에서 부류 50:50 재정규화) 뒤 a107 과 같은 규칙(풀 4롤아웃 중 >= 3 이 첫 답과 다름)으로 route_blind 를 붙인다.
검증: --check 는 maxp=6000 으로 돌려 기존 le6000 parquet 과 행·무게가 같은지 본다(재현성).
CPU 전용. 사용: python a109_long_data.py [--check]"""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import argparse, sys
import os; sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd  # noqa: E402
import a75_model2 as A  # noqa: E402
import a107_route_data as R  # noqa: E402

D, M2 = A.D + "data/", A.D + "models/Qwen3-4B-Instruct-2507"
OLD = D + "mc_pfx_commit_dapo_screen_plain_le6000.parquet"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="maxp=6000 재현 검사(기존 le6000 과 비교)만 한다")
    ap.add_argument("--maxp", type=int, default=9000)
    a = ap.parse_args()
    if a.check:
        A.weights("dapo", M2, 6000, "chk6000")
        x, y = pd.read_parquet(OLD), pd.read_parquet(D + "mc_pfx_commit_dapo_screen_plain_chk6000.parquet")
        ex, ey = list(x["extra_info"]), list(y["extra_info"])
        same = len(x) == len(y) and all(p["pfx_id"] == q["pfx_id"] and abs(p["sample_weight"] - q["sample_weight"]) < 1e-9 for p, q in zip(ex, ey))
        print("reproduce le6000:", same, len(x), len(y))
        return
    A.weights("dapo", M2, a.maxp, "long9000")
    src, out = D + "mc_pfx_commit_dapo_screen_plain_long9000.parquet", D + "mc_pfx_commit_dapo_screen_plain_long9000_route.parquet"
    sys.argv = ["a107", "--src", src, "--out", out]
    R.main()


if __name__ == "__main__":
    main()
