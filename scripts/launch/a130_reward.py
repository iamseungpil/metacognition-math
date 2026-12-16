"""a130: our outcome grader for the public baselines (environment, not method): same call as mc/pool.py,
grade_math(full response text, gold). verl custom_reward_function entry (name=compute_score)."""
import sys

sys.path.insert(0, __import__("os").environ.get("RLBT_REPO") or "/home/ubuntu/seungpil/metacognition-math")
from mc.grade import boxed_answer, grade_math


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    ok = bool(grade_math(solution_str, str(ground_truth)))
    return {"score": 1.0 if ok else 0.0, "acc": 1.0 if ok else 0.0, "pred": boxed_answer(solution_str) or ""}
