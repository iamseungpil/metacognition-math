"""a253 (12-06): stage-2 (q2c) rollout probe. Same env as the verl stage-2 run (sdanalysis: transformers 4.57.1, vLLM 0.15.1).
usage: python a253_rope_probe.py TAG MODEL_DIR OUT_DIR   (64 problems of the w3200 parquet, seed 0, k=4, cap 20480, T=1, top_p=1)
Prints rope_theta as vLLM sees it; grades with a130_reward.compute_score; writes OUT_DIR/TAG.jsonl + OUT_DIR/TAG.summary.json."""
import json, sys, time
sys.path.insert(0, "/hdd_data/seungpil/scratch/analysis/u_checks_0925")
import numpy as np, pandas as pd
from a130_reward import compute_score
from vllm import LLM, SamplingParams

tag, mdir, out = sys.argv[1], sys.argv[2], sys.argv[3]
CAP, K = 20480, 4
df = pd.read_parquet("/hdd_data/seungpil/scratch/data/pub_train_hedgeprobs_w3200.parquet").sample(64, random_state=0)
llm = LLM(model=mdir, dtype="bfloat16", max_model_len=2048 + CAP + 256, gpu_memory_utilization=0.85, seed=0)
hf = llm.llm_engine.model_config.hf_config
rope = getattr(hf, "rope_theta", None)
print(f"[a253] {tag} vLLM hf_config.rope_theta={rope} rope_scaling={getattr(hf, 'rope_scaling', None)}", flush=True)
tok = llm.get_tokenizer()
prompts = [tok.apply_chat_template([dict(m) for m in p], tokenize=False, add_generation_prompt=True, enable_thinking=False)
           for p in df["prompt"]]
sp = SamplingParams(n=K, temperature=1.0, top_p=1.0, top_k=-1, max_tokens=CAP, seed=0)
t0 = time.time(); outs = llm.generate(prompts, sp); dt = time.time() - t0
rows = []
for (_, r), o in zip(df.iterrows(), outs):
    gt = r["reward_model"]["ground_truth"]
    for c in o.outputs:
        txt = c.text; s = compute_score(r["data_source"], txt, gt)
        fb = txt.find("\\boxed"); fb_tok = len(tok(txt[:fb])["input_ids"]) if fb >= 0 else None
        rows.append(dict(idx=int(r["extra_info"]["index"]), gt=str(gt), ok=s["score"], pred=s["pred"], ntok=len(c.token_ids),
                         finish=c.finish_reason, cut=len(c.token_ids) >= CAP, boxed=fb >= 0, first_box_tok=fb_tok, text=txt))
with open(f"{out}/{tag}.jsonl", "w") as f:
    for x in rows: f.write(json.dumps(x, ensure_ascii=False) + "\n")
ok = np.array([x["ok"] for x in rows]); fbt = [x["first_box_tok"] for x in rows if x["first_box_tok"] is not None]
summ = dict(tag=tag, model=mdir, rope_theta=rope, n=len(rows), acc=float(ok.mean()), mean_tok=float(np.mean([x["ntok"] for x in rows])),
            cut=float(np.mean([x["cut"] for x in rows])), no_box=float(np.mean([not x["boxed"] for x in rows])),
            eos_wrong=float(np.mean([(not x["cut"]) and x["ok"] == 0 for x in rows])),
            first_box_tok_median=float(np.median(fbt)) if fbt else None, first_box_tok_mean=float(np.mean(fbt)) if fbt else None, gen_sec=dt)
print("[a253] SUMMARY " + json.dumps(summ), flush=True)
json.dump(summ, open(f"{out}/{tag}.summary.json", "w"), indent=1)
