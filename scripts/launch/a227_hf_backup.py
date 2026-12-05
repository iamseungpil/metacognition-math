# a227 (11-25): backup to HF before the GPU box may go down. Private repos. Token from env (HF_TOKEN), never printed.
#  1) dataset iamseungpil/metacot-cd9-data: training prefix data + eval outputs (summary.json, texts.jsonl) as one tar per run family
#  2) model iamseungpil/rlbt-ckpt-archive: merged bf16 weights under method_1125/<name>, ours first, then baselines; skips names already on HF
import os, sys, glob, tarfile, time
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"]); D = "/hdd_data/seungpil/scratch"; T = "/hdd_data/seungpil/tmp/hf_1125"
def log(*a): print(time.strftime("%m-%d %H:%M"), *a, flush=True)
DS = "iamseungpil/metacot-cd9-data"; have = set(api.list_repo_files(DS, repo_type="dataset"))
for f in ("mc_pfx_hedge_route.parquet",):
    if f"data/{f}" not in have:
        api.upload_file(path_or_fileobj=f"{D}/data/{f}", path_in_repo=f"data/{f}", repo_id=DS, repo_type="dataset"); log("data", f)
FAM = ["f_TdecayB0", "f_TdecayL20k100W20", "f_TdecayL30k100W20", "f_Toff", "f_TmixL30", "f_pub_r20kwA20", "f_pub_r20kw_rlrt", "f_pub_r20kw_grpo",
       "f_pub_r20kw_rlsd", "f_pub_r20kw_sdpo", "f_pub_r20kw_opsd", "f_pub_rlrt"]
for fam in FAM:
    name = f"eval_1125/{fam}.tar"
    dirs = sorted(d for d in glob.glob(f"{D}/eval/{fam}*") if os.path.isdir(d))
    if not dirs: continue
    tp = f"{T}/{fam}.tar"
    with tarfile.open(tp, "w") as tf:
        for d in dirs:
            for fn in ("summary.json", "texts.jsonl", "meta.json"):
                p = os.path.join(d, fn)
                if os.path.exists(p): tf.add(p, arcname=os.path.join(os.path.basename(d), fn))
    api.upload_file(path_or_fileobj=tp, path_in_repo=name, repo_id=DS, repo_type="dataset"); os.remove(tp); log("eval", fam, len(dirs), "dirs")
MR = "iamseungpil/rlbt-ckpt-archive"; on = {f.split("/")[1] for f in api.list_repo_files(MR) if f.count("/") >= 2}
order = ["TdecayL20k100W20c7", "TdecayL20k100W20_s3", "TdecayL30k100W20_s3_step20", "ToffR2", "Toff3R2", "TdecayL20k100W20_s5", "TdecayL20k100W20_s7",
         "TdecayL30k100W20", "pub_r20kwA20", "TmixL30", "pub_r20kw_rlrt", "pub_r20kw_grpo", "pub_r20kw_rlsd", "pub_r20kw_sdpo", "pub_r20kw_opsd"]
todo = []
for k in order:
    for d in sorted(glob.glob(f"{D}/models/merged_{k}*")):
        n = os.path.basename(d)
        if n not in on and n not in todo and os.path.exists(f"{d}/model.safetensors") or (n not in on and n not in todo and glob.glob(f"{d}/*.safetensors")): todo.append(n)
log("weights to upload:", len(todo))
for n in todo:
    try:
        api.upload_folder(folder_path=f"{D}/models/{n}", path_in_repo=f"method_1125/{n}", repo_id=MR); log("weights", n)
    except Exception as e: log("FAILED", n, type(e).__name__, str(e)[:120])
log("done")
