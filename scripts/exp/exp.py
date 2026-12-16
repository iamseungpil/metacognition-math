#!/usr/bin/env python3
"""exp.py NAME [--print|--dry|--submit] — one row of scripts/exp/experiments.tsv -> one command (see scripts/exp/README.md).
--print: the queue command · --dry: run it with PRINT_CMD=1 (no GPU, nothing written) · --submit: put it in the GPU queue."""
import os, re, shlex, subprocess, sys  # noqa: E401
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paths import OVERRIDDEN, P  # noqa: E402 — configs/paths.yaml (+ paths.local.yaml, RLBT_* env)
REPO = Path(os.environ.get("EXP_REPO") or HERE.parents[1]).resolve()
LIVE, DD, MODELS = P["repo"], P["data"], P["models"]
PRE = f". {LIVE}/scripts/exp/paths.sh >/dev/null && " if OVERRIDDEN else ""   # another server: the job reads the same paths; the original server: command unchanged
COLS = ["name", "hyp", "base", "method", "data", "cap", "steps", "keeps", "seed", "model", "env", "prio", "pass", "status"]
CTRL = ["PFX_DISTILL=0", "PFX_OPSD_K=0", "PFX_TEACHER_CTX="]   # ctrl_cont = RLBT recipe with the teacher off


def rows(path=HERE / "experiments.tsv") -> dict:
    out = {}
    for ln in path.read_text().splitlines():
        if not ln.strip() or ln.startswith("#") or ln.startswith("name\t"):
            continue
        f = ln.split("\t")
        if len(f) != len(COLS) or f[0] in out:
            sys.exit(f"[exp] bad or duplicate row ({len(f)} fields, want {len(COLS)}): {ln[:80]}")
        out[f[0]] = dict(zip(COLS, f))
    return out


def merge_env(base: list, own: list) -> list:
    """KEY=VAL tokens; a later key replaces an earlier one in place (order kept)."""
    out = list(base)
    for t in own:
        k = t.split("=", 1)[0]
        hit = [i for i, x in enumerate(out) if x.split("=", 1)[0] == k]
        out.__setitem__(hit[0], t) if hit else out.append(t)
    return out


def resolve(name: str, table: dict, seen=()) -> dict:
    """Row with `^` columns taken from its base row; env `^ K=V ...` = base env + these tokens."""
    if name not in table or name in seen:
        sys.exit(f"[exp] no row {name!r} (or a base cycle)")
    r = dict(table[name])
    if r["base"] in ("-", ""):
        if any(v == "^" or v.startswith("^ ") for v in r.values()):
            sys.exit(f"[exp] {name}: ^ without base")
        return r
    b = resolve(r["base"], table, (*seen, name))
    for c in COLS[3:]:
        if r[c] == "^":
            r[c] = b[c]
        elif c == "env" and r[c].startswith("^ "):
            r[c] = shlex.join(merge_env(shlex.split(b["env"]), shlex.split(r[c][2:])))
    return r


path = lambda v, root: v if v.startswith("/") else f"{root}/{v}"   # noqa: E731


def command(r: dict) -> str:
    """Queue command of a resolved row (PRINT_CMD=1 is inserted right before `bash` by --dry)."""
    m, env = r["method"], shlex.split("" if r["env"] == "-" else r["env"])
    env = [re.sub(r"\{(\w+)\}", lambda k: P.get(k.group(1), k.group(0)), t) for t in env]   # {data} etc. = paths.yaml keys; {G} of a blind note stays
    kv = [("JOBNAME", r["name"])] if m in ("rlbt", "ctrl_cont", "cont") else []
    opt = lambda k, c, f=str: [(k, f(r[c]))] if r[c] != "-" else []   # noqa: E731
    if m in ("rlbt", "ctrl_cont", "cont"):
        vx = [t for t in env if t.split("=", 1)[0].startswith(("PFX_", "MC_")) or t.startswith("KL_COEF=")] + (CTRL if m == "ctrl_cont" else [])
        lk = [(k, v.replace("\\n", "\n") if k == "BN" else v) for k, v in (t.split("=", 1) for t in env if t not in vx)]   # BN: \n in the table = newline
        kv += [("TMPDIR", P["tmp"]), ("SEED", r["seed"]), ("LSTEPS", r["steps"])] + opt("RL_PFX", "cap")
        kv += opt("TR_DATA", "data", lambda v: path(v, DD))
        kv += opt("R2_MODEL" if m == "cont" else "MODEL_PATH", "model", lambda v: path(v, MODELS))
        kv += ([] if m == "cont" else opt("KEEPS", "keeps")) + lk + [("VX", " ".join(vx))]
        if m != "cont" and str(REPO) != LIVE:
            kv.append(("RLBT_REPO", str(REPO)))
        launcher, cwd = ("archive/launch_closed_1217/a225_round_coef.sh" if m == "cont" else "scripts/exp/rlbt.sh"), REPO
    elif m.startswith("pub_") or m == "stage2_grpo":
        arm = "grpo" if m == "stage2_grpo" else m[4:]
        kv += [("STEPS", r["steps"])] + opt("KEEP_STEPS", "keeps") + opt("MODEL_PATH", "model", lambda v: path(v, MODELS))
        kv += opt("PUB_DATA", "data", lambda v: path(v, DD)) + opt("RESP_LEN", "cap")
        kv += [tuple(t.split("=", 1)) for t in env] + [("ARM", arm), ("SEED", r["seed"])]
        launcher, cwd = "scripts/exp/control.sh", REPO
    else:
        sys.exit(f"[exp] {r['name']}: method {m!r} is not runnable (closed or history row)")
    return f"cd {cwd} && {PRE}" + " ".join(f"{k}={shlex.quote(v)}" for k, v in kv) + f" bash {launcher}"


def banner(r: dict) -> str:
    """§7-1 rule 7: the row to compare against and where the step metrics are logged."""
    L = P["logs"]
    lpfx = next((t.split("=", 1)[1] for t in shlex.split(r["env"]) if t.startswith("LPFX=")), "") if r["env"] != "-" else ""
    log = (f"{L}/pub_{lpfx}{'grpo' if r['method'] == 'stage2_grpo' else r['method'][4:]}_s{r['seed']}.log (verl step lines)" if r["method"].startswith(("pub_", "stage2"))
           else f"{L}/queue_{r['name']}.log and {L}/<lineage LA/LB of --dry>.log ([MC][PFX] step= / [MC] step= lines)")
    return f"[exp] {r['name']}: {r['hyp']}\n[exp] baseline row: {r['base']} · pass: {r['pass']}\n[exp] step metrics: {log}"


def main(argv):
    if not argv or argv[0].startswith("-"):
        sys.exit(__doc__)
    name, mode = argv[0], (argv[1] if len(argv) > 1 else "--print")
    r = resolve(name, rows())
    if len(argv) > 2:   # --run STEPS: stop early at this step; the next run of the row continues from there
        r["steps"] = str(int(argv[2]))
    cmd = command(r)
    print(banner(r), file=sys.stderr)
    if mode == "--print":
        print(cmd)
    elif mode == "--dry":
        if r["method"] == "cont":
            sys.exit("[exp] a225 (method cont) has no PRINT_CMD mode — no dry run")
        head, _, tail = cmd.rpartition(" bash ")
        sys.exit(subprocess.call(["bash", "-c", f"{head} PRINT_CMD=1 bash {tail}"], env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}))
    elif mode == "--run":   # run it here, inside a Slurm job (scripts/slurm/node.sh)
        sys.exit(subprocess.call(["bash", "-c", cmd]))
    elif mode == "--submit":
        if str(REPO) != LIVE:
            sys.exit("[exp] submit only from the live repo")
        sys.exit(subprocess.call([P["env_cpu"] + "/bin/python", f"{LIVE}/scripts/local/gpu_queue.py", "submit", "--name", name,
                                  "--priority", r["prio"], "--need-mb", "70000", "--cmd", cmd]))
    else:
        sys.exit(f"[exp] unknown mode {mode}")


if __name__ == "__main__":
    main(sys.argv[1:])
