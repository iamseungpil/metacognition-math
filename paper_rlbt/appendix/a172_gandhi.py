# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a172_gandhi.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""a172 (11-05): Gandhi et al. (2025) four cognitive behaviours in test solutions, judged by Claude Haiku 5.5.

Behaviours: verification, backtracking, subgoal setting, backward chaining. Each is counted separately before and
after the first \\boxed answer (a marker is inserted there). Methods are compared at each method's best step.
Sample: the first K solutions of each of the 90 contest problems (AIME24, AIME25, HMMT25).

  python a172_gandhi.py pilot [N]      direct calls on N solutions of RLBT 20 (cost check)
  python a172_gandhi.py submit [K]     one Message Batch per method (50% price), ids -> OUT/batches.json
  python a172_gandhi.py collect        fetch finished batches -> OUT/<method>.jsonl + OUT/summary.json
The key is read from /home/ubuntu/seungpil/.env (never printed); base_url is fixed to the public API so the
ANTHROPIC_BASE_URL of the Claude Code session is ignored.
"""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import json, os, re, sys, time
from pathlib import Path
import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

E = (_ROOT + "/scratch/eval/")
OUT = Path(os.environ.get("RLBT_OUT_DIR", (_ROOT + "/scratch/analysis/u_checks_0925/gandhi_1105"))); OUT.mkdir(exist_ok=True)
MODEL = "claude-haiku-5-5"
RUNS = {"base": "rl_base", "pairsft": "f_pairshr_s3_step92", "grpo_full_100": "f_pub_grpo_s3_step100",
        "grpo_pfx_100": "f_Ctrl0_s3_step100" if Path(E + "f_Ctrl0_s3_step100_aime24/texts.jsonl").exists() else "f_hedgeC_s3_step100",
        "rlsd_100": "f_pub_rlsd_paper_s3_step100", "sdpo_20": "f_pub_sdpo_ema_s3_step20",
        "rlrt_60": "f_pub_rlrt_s3_step60", "rlbt_20": "f_TdecayB0_s3_step20"}
BEH = ["verification", "backtracking", "subgoal_setting", "backward_chaining"]
MARK = "\n\n[[FIRST ANSWER]]\n\n"
PROMPT = """You will read a model's solution to a competition math problem and count four reasoning behaviours (Gandhi et al., 2025).

Definitions (count distinct instances, not words):
- verification: the model checks an intermediate result or a candidate answer, e.g. substitutes it back, recomputes it another way, or tests it on a case, in order to confirm or refute it.
- backtracking: the model explicitly abandons an approach or a result it finds wrong or unpromising and goes back to try a different approach.
- subgoal_setting: the model breaks the problem into smaller intermediate goals it then pursues (e.g. "first find X, then use it to get Y").
- backward_chaining: the model reasons backward from the required result or answer to what would be needed to reach it.

The marker [[FIRST ANSWER]] (if present) shows where the model first wrote a boxed answer. Count each behaviour separately in the text BEFORE the marker and in the text AFTER it. If there is no marker, put all counts in the "before" fields and 0 in the "after" fields.

Problem:
{problem}

Solution:
{solution}"""
SCHEMA = {"type": "object", "additionalProperties": False,
          "properties": {f"{b}_{w}": {"type": "integer"} for b in BEH for w in ("before", "after")},
          "required": [f"{b}_{w}" for b in BEH for w in ("before", "after")]}


def client():
    key = os.environ["ANTHROPIC_API_KEY"]   # loaded by env.sh, never read from a file here
    return anthropic.Anthropic(api_key=key, base_url="https://api.anthropic.com")


def problems():
    """problem text per (bench, problem_id) from the base eval meta (texts.jsonl has no problem text)."""
    os.environ.setdefault("HF_HOME", (_ROOT + "/scratch/hf_home")); os.environ["HF_DATASETS_OFFLINE"] = "1"
    from datasets import load_dataset   # same ids/splits as the eval summary.json "dataset" fields; row i = problem_id i
    P = {}
    for b, (name, split) in {"aime24": ("HuggingFaceH4/aime_2024", "train"), "aime25": ("math-ai/aime25", "test"),
                             "hmmt25": ("MathArena/hmmt_feb_2025", "train")}.items():
        for i, row in enumerate(load_dataset(name, split=split)):
            P[(b, i)] = row["problem"]
    return P


def items(run, k):
    P = problems(); out = []
    for b in ("aime24", "aime25", "hmmt25"):
        seen = {}
        for l in open(E + f"{run}_{b}/texts.jsonl"):
            j = json.loads(l); pid = j["problem_id"]; seen[pid] = seen.get(pid, 0) + 1
            if seen[pid] > k: continue
            t = j["text"]; m = re.search(r"\\boxed\s*\{", t)
            sol = t[:m.start()] + MARK + t[m.start():] if m else t
            out.append({"id": f"{b}-{pid}-{seen[pid]}", "problem": P.get((b, pid), "(problem text not stored; judge from the solution)"), "solution": sol})
    return out


def params(it):
    return MessageCreateParamsNonStreaming(model=MODEL, max_tokens=16000,
        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": PROMPT.format(problem=it["problem"], solution=it["solution"])}])


def parse(msg):
    if msg.stop_reason == "refusal": return None
    txt = next((b.text for b in msg.content if b.type == "text"), None)
    return json.loads(txt) if txt else None


if __name__ == "__main__":
    mode = sys.argv[1]; c = client()
    if mode == "pilot":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 6; its = items(RUNS["rlbt_20"], 1)[:n]; tin = tout = 0
        for it in its:
            r = c.messages.create(**params(it)); tin += r.usage.input_tokens; tout += r.usage.output_tokens
            print(it["id"], parse(r))
        print(f"pilot n={n} input {tin} output {tout} tokens; est. cost ${tin*0.10/1e6 + tout*0.50/1e6:.4f}")
    elif mode == "submit":
        k = int(sys.argv[2]) if len(sys.argv) > 2 else 4; ids = {}
        for name, run in RUNS.items():
            its = items(run, k)
            b = c.messages.batches.create(requests=[Request(custom_id=f"{name}__{it['id']}", params=params(it)) for it in its])
            ids[name] = {"batch": b.id, "run": run, "n": len(its)}; print(name, run, len(its), b.id)
        (OUT / "batches.json").write_text(json.dumps(ids, indent=1))
    elif mode == "collect":
        ids = json.loads((OUT / "batches.json").read_text()); summ = {}
        for name, v in ids.items():
            st = c.messages.batches.retrieve(v["batch"])
            if st.processing_status != "ended": print(name, st.processing_status, st.request_counts); continue
            rows = []
            for res in c.messages.batches.results(v["batch"]):
                if res.result.type == "succeeded":
                    d = parse(res.result.message)
                    if d is not None: rows.append({"id": res.custom_id, **d})
            (OUT / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            summ[name] = {"run": v["run"], "n": len(rows), **{f: sum(r[f] for r in rows) / max(len(rows), 1) for f in SCHEMA["required"]}}
            print(name, {k: round(x, 2) for k, x in summ[name].items() if k not in ("run",)})
        (OUT / "summary.json").write_text(json.dumps(summ, indent=1))
