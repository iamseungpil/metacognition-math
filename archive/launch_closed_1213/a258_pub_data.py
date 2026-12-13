"""a258 (12-09): public-baseline train file for Qwen3-4B-Base = pub_train_hedgeprobs_w3200.parquet (same 3,200 weighted rows) with the prompt
rewritten to the public RLRT Base format (mc.context base_boxed: [user: problem + "\\n" + "Please reason step by step, ..."]). CPU only."""
import os, sys
os.environ["PROMPT_VARIANT"] = "base_boxed"; sys.path.insert(0, "/home/ubuntu/seungpil/metacognition-math")
import pandas as pd  # noqa: E402
from mc.context import build_math_prompt  # noqa: E402
D = "/hdd_data/seungpil/scratch/data/"; src, out = D + "pub_train_hedgeprobs_w3200.parquet", D + "pub_train_hedgeprobs_w3200_base4b.parquet"
df = pd.read_parquet(src)
assert all(str(list(p)[-1]["content"]) == str(e["problem"]) for p, e in zip(df["prompt"], df["extra_info"])), "user turn != extra_info.problem"
df["prompt"] = [build_math_prompt(str(e["problem"])) for e in df["extra_info"]]
df.to_parquet(out, index=False)
print(f"[a258] {out}: {len(df)} rows; prompt[0] = {df['prompt'][0]}")
