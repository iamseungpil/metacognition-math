#!/usr/bin/env python
"""Back up the public-setting (W) runs to private Hugging Face repos. Safe to run again: unchanged files are not sent twice.
  python scripts/exp/hf_sync.py [--dry]            data files, finished evaluations, training logs, code snapshot -> dataset repo DS
  python scripts/exp/hf_sync.py --models [--dry]   also the kept merged models of the judgment steps (20 60 100 200) -> model repo MS
  python scripts/exp/hf_sync.py --ckpt=REGEX [--steps=20,40] [--prune=20,200] [--dry]
      only saved training weights, one commit per step: checkpoints/pub/<RUN>/global_step_N and checkpoints/keep_hedge/<RUN>_stepN (RUN matches REGEX)
      -> MS raw_fp32/<RUN>/step_NNN. Optimizer state is not sent. --prune=KEEP deletes, under pub/ only, the local folder of a step whose
      files were all verified on HF; the steps listed in KEEP and the latest complete step always stay. --prune=none keeps only the latest.
Needs HF_TOKEN (set -a; source /home/ubuntu/seungpil/.env; set +a). A file with a token-like string is never sent.
After each group: every sent file must have the same size on HF, and the same sha256 when HF stores it as LFS."""
import glob, hashlib, os, re, shutil, sys, tarfile, time
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__))); from paths import P, HF  # noqa: E401,E702 — configs/paths.yaml
from huggingface_hub import CommitOperationAdd, HfApi

D, REPO = P["work"], P["repo"]
DS, MS, TAG = HF["data_repo"], HF["ckpt_repo"], "w200_1212"
DRY, MODELS = "--dry" in sys.argv, "--models" in sys.argv
SECRET = re.compile(rb"hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{30,}|github_pat_\w{30,}|wandb_v1_\w{20,}|olp_[A-Za-z0-9]{20,}|WANDB_API_KEY *= *['\"]?[0-9a-f]{20,}")
api = None if DRY else HfApi(token=os.environ["HF_TOKEN"])


def clean(p, weights=(".safetensors", ".pt", ".bin")):
    if p.endswith(weights): return True
    with open(p, "rb") as f:
        tail = b""
        while b := f.read(1 << 24):
            if SECRET.search(tail + b): print("SKIP (token-like string):", p); return False
            tail = b[-100:]
    return True


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 24): h.update(b)
    return h.hexdigest()


def send(repo, typ, pairs, msg):   # pairs = [(local file, path in repo)]; True = every given file is on HF with the right content
    n = len(pairs); pairs = [(l, r) for l, r in pairs if os.path.isfile(l) and clean(l)]
    gb = sum(os.path.getsize(l) for l, _ in pairs) / 1e9
    if DRY or not pairs: print(f"[dry] {repo} | {msg}: {len(pairs)} files, {gb:.2f} GB"); return False
    api.create_commit(repo, [CommitOperationAdd(path_in_repo=r, path_or_fileobj=l) for l, r in pairs], commit_message=msg, repo_type=typ)
    far, bad = {s.rfilename: s for s in api.repo_info(repo, repo_type=typ, files_metadata=True).siblings}, []
    for l, r in pairs:
        s = far.get(r); ok = s is not None and s.size == os.path.getsize(l)
        if ok and s.lfs: ok = (s.lfs["sha256"] if isinstance(s.lfs, dict) else s.lfs.sha256) == sha(l)
        if not ok: bad.append(r)
    print(f"{time.strftime('%m-%d %H:%M')} {repo} | {msg}: {len(pairs)} files, {gb:.2f} GB, verified {len(pairs) - len(bad)}, MISMATCH {bad[:5]}", flush=True)
    return not bad and len(pairs) == n


def tree(root, sub, keep=lambda p: True):
    return [(p, f"{sub}/{os.path.relpath(p, root)}") for p in sorted(glob.glob(root + "/**", recursive=True)) if os.path.isfile(p) and keep(p)]


def ckpt_steps(rx, steps):   # [(run, step, folder, latest complete step or None)] of the saved weights, in step order
    out = []
    for lat in glob.glob(f"{D}/checkpoints/pub/*/latest_checkpointed_iteration.txt"):
        root = os.path.dirname(lat); last = int(open(lat).read())
        out += [(os.path.basename(root), int(d.rsplit("_", 1)[1]), d, last) for d in glob.glob(root + "/global_step_*")]
    for d in glob.glob(f"{D}/checkpoints/keep_hedge/*_step*"):
        run, s = os.path.basename(d).rsplit("_step", 1); out.append((run, int(s), d, None))
    return sorted(x for x in out if re.fullmatch(rx, x[0]) and not x[0].endswith("_smoke") and (not steps or x[1] in steps) and (x[3] is None or x[1] <= x[3]))


def sync_ckpt(rx, steps, keep):   # keep = None: delete nothing
    for run, s, d, last in ckpt_steps(rx, steps):
        pairs = tree(d + "/actor", f"raw_fp32/{run}/step_{s:03d}/actor", lambda p: not os.path.basename(p).startswith(("optim_", "extra_state_")))
        if sum("/model_world_size_" in l for l, _ in pairs) != int((re.search(r"world_size_(\d+)_", " ".join(l for l, _ in pairs)) or [0, -1])[1]):
            print(f"SKIP {run} step {s}: not all weight shards are there"); continue
        prune = keep is not None and last is not None and s != last and s not in keep
        if send(MS, "model", pairs, f"{run} step {s}" + (" (then delete the local folder)" if prune else "")) and prune:
            shutil.rmtree(d); print("deleted", d, flush=True)


ARG = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
if "ckpt" in ARG:
    num = lambda k: {int(x) for x in ARG[k].split(",") if x.isdigit()}
    sync_ckpt(ARG["ckpt"], num("steps") if "steps" in ARG else set(), num("prune") if "prune" in ARG else None); sys.exit()


data = [(f"{D}/data/{a}", f"dapo_asis_1212/q4inst_base_boxed/{b}") for a, b in (
    ("mc_pfx_dapoasis_base_boxed.parquet", "rlbt_rows_keepall.parquet"), ("pub_train_dapoasis_base_boxed_all.parquet", "controls_train_all.parquet"),
    ("opsd_refs_dapoasis_base_boxed.json", "opsd_refs.json"), ("opsd_refs_dapoasis_base_boxed.summary.json", "opsd_refs.summary.json"))]
for m in ("q8nt", "q17nt"):   # first attempts of the other model sizes, when their generation jobs are done (16 shards each)
    g = sorted(glob.glob(f"{D}/data/std3200/gen_asis_{m}_base_boxed/shard*of*.jsonl"))
    if g and len(g) == int(g[0].rsplit("of", 1)[1].split(".")[0]): data += [(p, f"dapo_asis_1212/{m}_base_boxed/{os.path.basename(p)}") for p in g]
send(DS, "dataset", data, "data of the public setting")
ev = [d for pre in ("f4bb_", "fbb_") for n in ("W_", "pub_W200_", "I4base_") for d in sorted(glob.glob(f"{D}/eval/{pre}{n}*")) if os.path.isfile(d + "/summary.json")]
send(DS, "dataset", [x for d in ev for x in tree(d, f"eval_{TAG}/{os.path.basename(d)}")], f"evaluations ({len(ev)} finished)")
logs = [(p, os.path.basename(p)) for pat in ("pub_W200_*", "queue_rl_W_*", "a26?_*_rl_W_*") for p in sorted(glob.glob(f"{D}/logs/{pat}"))]
for d in sorted(glob.glob(f"{D}/checkpoints/mc_*dapoHw*_r7168b32")):   # RLBT and analysis runs: step records and the run's environment
    logs += [(f"{d}/{f}", re.search(r"dapoH(w[a-z]+)_", d).group(1) + "/" + f) for f in ("pfx_rollouts.jsonl", "RUN_ENV.txt", "FIRST_REF_PFX.json")]
send(DS, "dataset", [(p, f"logs_{TAG}/{r}") for p, r in logs if os.path.isfile(p) and os.path.getsize(p) < 3e8], "training logs")
snap = f"{P['tmp']}/metacognition-math_{time.strftime('%Y%m%d')}.tar.gz"
skip = lambda t: None if any(x in t.name.split("/") for x in (".git", "__pycache__")) or os.path.basename(t.name).startswith(".env") or t.size > 5e7 else t
with tarfile.open(snap, "w:gz") as tf:   # working tree of the active code and documents (the git remote is public and holds only part of it)
    for x in ("mc", "tests/mc", "scripts", "configs", "docs", "tasks", "CLAUDE.md", "paper_rlbt", "paper", "archive/launch_closed_1213", "archive/exp_closed_1213"):
        if os.path.exists(f"{REPO}/{x}"): tf.add(f"{REPO}/{x}", arcname=x, filter=skip)
send(DS, "dataset", [(snap, f"code_snapshots/{os.path.basename(snap)}")], "code and document snapshot")
if MODELS:
    if not DRY: api.create_repo(MS, private=True, exist_ok=True)
    for d in sorted(glob.glob(f"{D}/models/merged_*_step*")):
        m = re.fullmatch(r"merged_((?:W_|pub_W200_)\w+?_step(\d+))_step\2", os.path.basename(d)); w = d + "/model.safetensors"
        if m and m.group(2) in ("20", "60", "100", "200") and os.path.isfile(w) and time.time() - os.path.getmtime(w) > 1200:
            send(MS, "model", tree(d, m.group(1)), f"kept model {m.group(1)}")
