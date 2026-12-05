r"""a176 (11-06): Pair-SFT data for THINKING mode = a141_pair_data.py with two patches of a84_sft_data (MC_THINK=1 required):
  POOL_MAXTOK = env POOL_MAXTOK (the whole-solution training cap: 16384 for 1.7B, 24576 for 8B; pool attempts were generated at 32,768, so 8,192 would
  drop almost every thinking solution) and y' loses its leading "<think>" (the prefix already opened the think block; the bridge + y' stay inside it).
usage: MC_THINK=1 POOL_MAXTOK=16384 python a176_pair_data.py <a141_pair_data.py args>"""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
assert os.environ.get("MC_THINK") == "1", "a176: export MC_THINK=1"
import a141_pair_data as P  # noqa: E402
import a84_sft_data as A  # noqa: E402

A.POOL_MAXTOK = int(os.environ["POOL_MAXTOK"])
_orig = A.pair_target
A.pair_target = lambda close, y2: _orig(close, re.sub(r"^\s*<think>\s*", "", y2))
if __name__ == "__main__":
    P.main()
