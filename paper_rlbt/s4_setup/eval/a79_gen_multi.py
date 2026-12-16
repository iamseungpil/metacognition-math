# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a79_gen_multi.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""a79_gen_multi (11-01): a79_gen.py 와 같은 생성·같은 산출물을, 여러 시험지를 **엔진 1회 적재 + generate 1회**로 만든다
(긴 꼬리가 시험지끼리 겹쳐 KV 가 비는 시간이 준다). 표집 인자·k·max_tokens·프롬프트·채점·행 스키마는 a79_gen 과 같다
(mc.rollout.single_pass 를 그대로 부르고 결과만 시험지별로 쪼갠다).
  python a79_gen_multi.py --model_path M --k 16 [표집 인자] --bench OUT_DIR=DATASET [--bench OUT_DIR2=DATASET2 ...]
OUT_DIR/texts.jsonl 이 이미 있으면 그 시험지는 건너뛴다. 채점(summary.json)은 a79_gen.py --grade 로 시험지마다 떼어 낸다."""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import argparse, json, os, subprocess, sys
from pathlib import Path
sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO))
HERE = Path(__file__).resolve().parent


def put(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp"); tmp.write_text(text); os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="single"); ap.add_argument("--model_path", required=True)
    ap.add_argument("--bench", action="append", required=True, help="OUT_DIR=DATASET (반복)")
    ap.add_argument("--k", type=int, default=1); ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--gpu_util", type=float, default=0.80); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_tokens", type=int, default=12288); ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=1.0); ap.add_argument("--top_k", type=int, default=-1)
    a = ap.parse_args()
    todo = []
    for b in a.bench:
        o, ds = b.split("=", 1); o = Path(o)
        if (o / "texts.jsonl").is_file() and (o / "texts.jsonl").stat().st_size > 0:
            print(f"[a79_multi] skip (exists) {o}", flush=True); continue
        todo.append((o, ds))
    if not todo:
        return
    from mc.rollout import build_engine, load_problems, single_pass
    probs, spans = [], []
    for o, ds in todo:
        p = load_problems(ds, a.limit or 0); spans.append((len(probs), len(p))); probs += p
    llm, tok = build_engine(a.model_path, max_tokens=a.max_tokens, gpu_util=a.gpu_util, seed=a.seed)
    k = max(1, a.k)
    rows = single_pass(llm, tok, probs, k=k, max_tokens=a.max_tokens, temperature=a.temperature, top_p=a.top_p,
                       top_k=a.top_k, seed=a.seed)
    assert len(rows) == len(probs) * k, (len(rows), len(probs), k)
    for (o, ds), (s, n) in zip(todo, spans):
        part = []
        for r in rows[s * k:(s + n) * k]:
            gi = int(r["problem_id"]) - s
            part.append({**r, "group_id": f"g{gi}", "problem_id": gi})   # 키 순서 유지(dict 갱신)
        o.mkdir(parents=True, exist_ok=True)
        put(o / "meta.json", json.dumps({"protocol": a.protocol, "model_path": a.model_path, "dataset": ds, "k": a.k,
                                         "seed": a.seed, "max_tokens": a.max_tokens, "temperature": a.temperature,
                                         "top_p": a.top_p, "top_k": a.top_k}))
        put(o / "texts.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part))
        log = open(o / "grade.log", "a")
        subprocess.Popen([sys.executable, str(HERE / "a79_gen.py"), "--grade", str(o)], stdout=log, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        print(f"[a79_multi] {len(part)} rows → {o}; grading detached", flush=True)


if __name__ == "__main__":
    main()
