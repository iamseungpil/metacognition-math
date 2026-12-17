"""Take the training problems out of the step-choice set: hdev_all.parquet -> hdev_clean.parquet, and list the MATH-500 problems that were trained on.
usage: clean_dev.py        A problem counts as trained on when its first 80 letters and digits (or all of them, if shorter) equal those of a training problem."""
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mc.rollout import load_problems  # noqa: E402
from scripts.exp.paths import P  # noqa: E402

D = Path(P["data"])
key = lambda s: re.sub(r"\W+", "", str(s).lower())[:80]   # noqa: E731
train = {key(x) for x in pd.read_parquet(D / "mc_pfx_dapoasis_base_boxed.parquet").problem}
train |= {key(e["problem"]) for e in pd.read_parquet(D / "pub_train_dapoasis_base_boxed_all.parquet").extra_info}
dev = pd.read_parquet(D / "hdev_all.parquet"); clean = dev[[key(x) not in train for x in dev.problem]].reset_index(drop=True)
clean.to_parquet(D / "hdev_clean.parquet", index=False)
seen = [i for i, r in enumerate(load_problems("hf:HuggingFaceH4/MATH-500:test")) if key(r["problem"]) in train]
(D / "math500_trained.json").write_text(json.dumps(seen))
print(f"hdev {len(dev)} -> {len(clean)}; MATH-500 problems in the training data: {len(seen)} -> math500_trained.json")
