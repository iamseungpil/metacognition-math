"""Generate (GPU) or grade (CPU) the answers of one test set. Called by scripts/exp/eval.sh.
  python eval_generate.py --model_path M --k 16 [sampling] --bench OUT_DIR=DATASET [--bench ...]   -> OUT_DIR/{meta.json,texts.jsonl}
  python eval_generate.py --grade OUT_DIR                                                        -> OUT_DIR/summary.json
Several --bench share one engine and one generate call. A finished OUT_DIR is skipped. Grading = mc.eval.summarize_single."""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def put(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def grade(out: Path) -> None:
    from mc.eval import load_jsonl, summarize_single
    summ = summarize_single(load_jsonl(str(out / "texts.jsonl")))
    summ.update(json.loads((out / "meta.json").read_text()))
    put(out / "summary.json", json.dumps(summ, ensure_ascii=False, indent=2, default=float))
    print(f"[eval] graded {out} acc={summ['acc']:.4f}", flush=True)


def generate(a: argparse.Namespace) -> None:
    todo = []
    for bench in a.bench:
        out, dataset = bench.split("=", 1)
        out = Path(out)
        if (out / "texts.jsonl").is_file() and (out / "texts.jsonl").stat().st_size > 0:
            print(f"[eval] skip (exists) {out}", flush=True)
        else:
            todo.append((out, dataset))
    if not todo:
        return
    from mc.rollout import build_engine, load_problems, single_pass
    problems, spans = [], []
    for _, dataset in todo:
        p = load_problems(dataset, a.limit or 0)
        spans.append((len(problems), len(p)))
        problems += p
    llm, tok = build_engine(a.model_path, max_tokens=a.max_tokens, gpu_util=a.gpu_util, seed=a.seed)
    k = max(1, a.k)
    sampling = dict(max_tokens=a.max_tokens, temperature=a.temperature, top_p=a.top_p, top_k=a.top_k, seed=a.seed)
    rows = single_pass(llm, tok, problems, k=k, **sampling)
    assert len(rows) == len(problems) * k, (len(rows), len(problems), k)
    for (out, dataset), (start, n) in zip(todo, spans):
        part = []
        for r in rows[start * k:(start + n) * k]:
            i = int(r["problem_id"]) - start
            part.append({**r, "group_id": f"g{i}", "problem_id": i})
        out.mkdir(parents=True, exist_ok=True)
        put(out / "meta.json", json.dumps({"protocol": a.protocol, "model_path": a.model_path, "dataset": dataset, "k": a.k, **sampling}))
        put(out / "texts.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part))
        print(f"[eval] {len(part)} rows -> {out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grade", metavar="OUT_DIR")
    ap.add_argument("--protocol", default="single")
    ap.add_argument("--model_path")
    ap.add_argument("--bench", action="append", help="OUT_DIR=DATASET (repeatable)")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--gpu_util", type=float, default=0.80)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_tokens", type=int, default=12288)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--top_k", type=int, default=-1)
    a = ap.parse_args()
    if a.grade:
        return grade(Path(a.grade))
    if not (a.model_path and a.bench):
        ap.error("--model_path and --bench are required")
    generate(a)


if __name__ == "__main__":
    main()
