"""a250 (12-05) a197 budget regrade (accuracy when every solution is cut to its first B tokens) on the 5 test sets for the current runs (CPU).
No new logic: loads a197_budget_regrade.py and swaps BENCH, RUNS and OUT only. Missing (run, step) pairs are skipped by a197.
-> /hdd_data/seungpil/scratch/analysis/a250_sec4/budget_regrade5.json"""
import importlib.util, sys
from pathlib import Path

_s = importlib.util.spec_from_file_location("a197", "/home/ubuntu/seungpil/metacognition-math/scripts/launch/a197_budget_regrade.py")
M = importlib.util.module_from_spec(_s); sys.modules["a197"] = M; _s.loader.exec_module(M)   # registered so ProcessPool can pickle M._grade
ST = (10, 20, 40, 60, 80, 100)
M.BENCH = ("aime24", "aime25", "hmmt25", "aime26", "hmmt26")
M.RUNS = {"RLBT": ("TdecayB0r_s3", ST), "RLBT_stage2": ("Q2C_grpo20k_s3", ST), "RLRT": ("pub_r20kw_rlrt_s3", ST),
          "GRPO_full": ("pub_r20kw_grpo_s3", ST), "GRPO_cont": ("Ctrl0W20_s3", ST), "RLBT_seefirst": ("TdecayS0W20_s3", ST),
          "RLBT_gold": ("TdecayEB0W20_s3", ST)}
M.OUT = Path("/hdd_data/seungpil/scratch/analysis/a250_sec4/budget_regrade5.json")
M.OUT.parent.mkdir(parents=True, exist_ok=True)
if __name__ == "__main__":
    M.main()
