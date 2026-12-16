# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a136_budget_force.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""a136 (10-29): 예산 강제(s1 "think longer") 대조 — 학습 안 한 바탕 모델이 «Wait» 이어쓰기로 B 만큼 길어지면 정확도가 오르나?
평가 전용. 프로토콜은 a117/a79_gen 과 같다(같은 데이터·프롬프트 plain·k16·온도 .7/.8/20·seed 11·총 38,912 토큰·마지막 \\boxed 채점).
규칙: 샘플이 EOS 로 멈췄는데 생성 토큰 < MIN_TOK 이면 WAIT_TEXT 를 붙여 prompt+text 에서 이어 쓴다(미완 샘플만 일괄).
      MIN_TOK 도달 · MAX_WAITS 회 · 총 CAP 토큰 중 먼저 오는 것에서 멈춘다. 이어쓰기는 토큰 id 로 한다(재토큰화 없음).
출력 = a79_gen 과 같은 texts.jsonl/meta.json/summary.json + 행마다 n_waits, first_answer, n_tok_first.
생성기는 주입 가능(`ForceGen` 규약) — CPU 단위시험은 a136_test.py.   채점: python a136_budget_force.py --grade DIR"""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import argparse, json, os, subprocess, sys
from pathlib import Path
sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO))

WAIT_TEXT = "\n\nWait, let me re-check my work carefully."
MIN_ROOM = 64   # 붙인 뒤 남은 토큰이 이보다 적으면 더 이어쓰지 않는다
BENCH = {"aime24": "hf:HuggingFaceH4/aime_2024:train", "aime25": "hf:math-ai/aime25:test",
         "hmmt25": "hf:MathArena/hmmt_feb_2025:train"}   # a117 과 같다


def put(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp"); tmp.write_text(text); os.replace(tmp, path)


# ── 강제 루프(순수 로직; 생성기·인코더 주입) ─────────────────────────────────────
# gen.first(problems, k) -> list[(prompt_ids, [out]*k)];  gen.cont(jobs) -> list[out]
#   job = {"prompt_ids": [...], "max_tokens": int, "seed": int};  out = {"ids": [...(끝 EOS 뺀 것)], "text": str, "finish": "stop"|"length"}
def force_rows(problems, gen, encode, answer_of, *, k, min_tok, max_waits, cap, seed, wait_text=WAIT_TEXT):
    st = []   # 샘플 상태
    for gi, (src, (pids, outs)) in enumerate(zip(problems, gen.first(problems, k))):
        for si, o in enumerate(outs):
            st.append({"gi": gi, "si": si, "gold": src["gold"], "pids": list(pids), "ids": list(o["ids"]), "text": o["text"],
                       "finish": o["finish"], "eos": 1 if o["finish"] == "stop" else 0, "waits": 0, "first": None, "n_first": None})
    wait_ids = list(encode(wait_text))
    rnd = 0
    while True:
        act = [s for s in st if s["finish"] == "stop" and len(s["ids"]) < min_tok and s["waits"] < max_waits
               and cap - len(s["ids"]) - len(wait_ids) >= MIN_ROOM]
        if not act:
            break
        rnd += 1
        for s in act:
            if s["waits"] == 0:
                s["first"] = answer_of(s["text"]); s["n_first"] = len(s["ids"]) + 1   # +1 = 그 EOS (기준선 n_tok 과 같은 셈)
            s["text"] += wait_text; s["ids"] += wait_ids; s["waits"] += 1
        jobs = [{"prompt_ids": s["pids"] + s["ids"], "max_tokens": cap - len(s["ids"]),
                 "seed": (seed + 7919 * rnd + 104729 * (s["gi"] * 100003 + s["si"])) % (2 ** 31 - 1)} for s in act]
        for s, o in zip(act, gen.cont(jobs)):
            s["text"] += o["text"]; s["ids"] += list(o["ids"]); s["finish"] = o["finish"]; s["eos"] = 1 if o["finish"] == "stop" else 0
        print(f"[a136] round {rnd}: continued {len(act)} samples", flush=True)
    rows = []
    for s in st:
        fin = answer_of(s["text"])
        rows.append({"group_id": f"g{s['gi']}", "problem_id": s["gi"], "gold": s["gold"], "text": s["text"], "final_answer": fin,
                     "n_tok": len(s["ids"]) + s["eos"], "truncated": int(s["finish"] == "length"), "n_waits": s["waits"],
                     "first_answer": fin if s["first"] is None else s["first"],
                     "n_tok_first": (len(s["ids"]) + s["eos"]) if s["n_first"] is None else s["n_first"]})
    return rows


# ── vLLM 생성기 ───────────────────────────────────────────────────────────────
class VllmGen:
    def __init__(self, model_path, *, cap, temperature, top_p, top_k, seed, variant, gpu_util=0.80):
        from mc.rollout import build_engine
        self.llm, self.tok = build_engine(model_path, max_tokens=cap, gpu_util=gpu_util, seed=seed)
        self.cap, self.seed, self.variant = cap, seed, variant
        self.kw = dict(temperature=temperature, top_p=top_p, top_k=top_k)
        eos = {self.tok.eos_token_id}
        gc = Path(model_path) / "generation_config.json"
        if gc.is_file():
            e = json.loads(gc.read_text()).get("eos_token_id")
            eos |= set(e if isinstance(e, list) else [e]) if e is not None else set()
        self.eos = {e for e in eos if e is not None}

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def _out(self, c):
        ids = list(c.token_ids)
        if c.finish_reason == "stop" and ids and ids[-1] in self.eos:
            ids = ids[:-1]   # 끝 EOS 는 이어쓸 문맥에서 뺀다(n_tok 에는 뒤에서 +1)
        return {"ids": ids, "text": c.text, "finish": "length" if c.finish_reason == "length" else "stop"}

    def first(self, problems, k):
        from vllm import SamplingParams
        from mc import context as ctx
        prompts = [ctx.turn1_prompt(self.tok, p["problem"], self.variant) for p in problems]
        outs = self.llm.generate(prompts, SamplingParams(n=k, max_tokens=self.cap, seed=self.seed, **self.kw))   # 기준선 평가와 같은 호출
        return [(list(o.prompt_token_ids), [self._out(c) for c in o.outputs]) for o in outs]

    def cont(self, jobs):
        from vllm import SamplingParams
        outs = self.llm.generate([{"prompt_token_ids": j["prompt_ids"]} for j in jobs],
                                 [SamplingParams(n=1, max_tokens=j["max_tokens"], seed=j["seed"], **self.kw) for j in jobs])
        return [self._out(o.outputs[0]) for o in outs]


# ── 채점·요약(a79_gen.grade 와 같은 요약 + 강제 지표) ──────────────────────────────
def summarize(rows, min_tok):
    from mc.eval import summarize_single
    from mc.grade import grade_answer
    s = summarize_single(rows); n = max(1, len(rows))
    fc = [bool(grade_answer(str(r.get("first_answer") or ""), str(r.get("gold") or ""))) for r in rows]
    lc = [bool(grade_answer(str(r.get("final_answer") or ""), str(r.get("gold") or ""))) for r in rows]
    s.update({"mean_n_tok": s["tok_per_row"], "mean_n_waits": sum(r["n_waits"] for r in rows) / n,
              "frac_forced": sum(r["n_waits"] > 0 for r in rows) / n, "frac_ge_min_tok": sum(r["n_tok"] >= min_tok for r in rows) / n,
              "frac_truncated": sum(r["truncated"] for r in rows) / n, "mean_n_tok_first": sum(r["n_tok_first"] for r in rows) / n,
              "first_acc": sum(fc) / n, "last_boxed_acc": sum(lc) / n,
              "first_to_last": {"wrong_to_right": sum((not f) and l for f, l in zip(fc, lc)),
                                "right_to_wrong": sum(f and not l for f, l in zip(fc, lc))}})
    return s


def grade(out: Path) -> None:
    meta = json.loads((out / "meta.json").read_text())
    from mc.eval import load_jsonl
    summ = summarize(load_jsonl(str(out / "texts.jsonl")), meta["min_tok"]); summ.update(meta)
    put(out / "summary.json", json.dumps(summ, ensure_ascii=False, indent=2, default=float))
    print(f"[a136] graded {out} acc={summ['acc']:.4f} first_acc={summ['first_acc']:.4f} tok={summ['mean_n_tok']:.0f} "
          f"waits={summ['mean_n_waits']:.2f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grade"); ap.add_argument("--model_path", default=(_ROOT + "/scratch/models/Qwen3-4B-Instruct-2507"))
    ap.add_argument("--k", type=int, default=16); ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--temperature", type=float, default=0.7); ap.add_argument("--top_p", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=20); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--benches", default="aime24,aime25,hmmt25")
    a = ap.parse_args()
    if a.grade:
        return grade(Path(a.grade))
    smoke = os.environ.get("SMOKE") == "1"
    min_tok = int(os.environ.get("MIN_TOK") or (1500 if smoke else 14000))
    max_waits = int(os.environ.get("MAX_WAITS") or (2 if smoke else 6))
    cap = int(os.environ.get("CAP") or (6000 if smoke else 38912))
    name = os.environ.get("NAME") or ("f_bforce_smoke" if smoke else "f_bforce_base")
    k, limit = (2, 2) if smoke else (a.k, a.limit)
    root = Path(os.environ.get("EVAL_ROOT") or (_ROOT + "/scratch/eval"))
    variant = os.environ.get("PROMPT_VARIANT") or "plain"
    todo = [b for b in a.benches.split(",") if not (root / f"{name}_{b}" / "texts.jsonl").is_file()
            or (root / f"{name}_{b}" / "texts.jsonl").stat().st_size == 0]
    if not todo:
        return print("[a136] all done already", flush=True)
    from mc.rollout import load_problems
    from mc.grade import boxed_answer
    gen = VllmGen(a.model_path, cap=cap, temperature=a.temperature, top_p=a.top_p, top_k=a.top_k, seed=a.seed, variant=variant)
    for b in todo:
        out = root / f"{name}_{b}"; out.mkdir(parents=True, exist_ok=True)
        probs = load_problems(BENCH[b], limit)
        print(f"[a136] {b}: {len(probs)} problems x k{k}  min_tok={min_tok} max_waits={max_waits} cap={cap}", flush=True)
        rows = force_rows(probs, gen, gen.encode, lambda t: boxed_answer(t) or "", k=k, min_tok=min_tok,
                          max_waits=max_waits, cap=cap, seed=a.seed)
        put(out / "meta.json", json.dumps({"protocol": "single+budget_force", "model_path": a.model_path, "dataset": BENCH[b], "k": k,
                                           "seed": a.seed, "max_tokens": cap, "temperature": a.temperature, "top_p": a.top_p,
                                           "top_k": a.top_k, "min_tok": min_tok, "max_waits": max_waits, "wait_text": WAIT_TEXT,
                                           "prompt_variant": variant, "smoke": smoke}))
        put(out / "texts.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        if smoke:
            grade(out)
        else:
            subprocess.Popen([sys.executable, __file__, "--grade", str(out)], stdout=open(out / "grade.log", "a"),
                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
                             env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        print(f"[a136] {b}: wrote {len(rows)} rows -> {out}; mean n_tok={sum(r['n_tok'] for r in rows)/len(rows):.0f} "
              f"mean waits={sum(r['n_waits'] for r in rows)/len(rows):.2f}", flush=True)


if __name__ == "__main__":
    main()
