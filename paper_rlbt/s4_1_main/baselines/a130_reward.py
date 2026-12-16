# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a130_reward.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""a130: our outcome grader for the public baselines (environment, not method): same call as mc/pool.py,
grade_math(full response text, gold). verl custom_reward_function entry (name=compute_score)."""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import sys

import os; sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO))
from mc.grade import boxed_answer, grade_math


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    ok = bool(grade_math(solution_str, str(ground_truth)))
    return {"score": 1.0 if ok else 0.0, "acc": 1.0 if ok else 0.0, "pred": boxed_answer(solution_str) or ""}
