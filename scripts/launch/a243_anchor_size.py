"""a243 (12-04) anchor on all 153 test problems for another base model (thinking Qwen3-1.7B / Qwen3-8B). No new logic: it loads
a238 / a238b / a239 and only swaps their module constants (base-eval dirs, model name, the a238 output dir that a239 reuses).
For the 4B, a238+a238b made the 67 mixed problems and a239 the rest; here both parts run into one OUT:
  OUT/mixed  = a238 layout (sel/{wrong_0,right_0,base,counts}.json, wrong_0/, right_0/, blind_t1/...)   <- a239.OLD
  OUT/all    = a239 layout (sel/..., blind_new/, blind_allright/, wrong_new/, right_new/, summary.json)
Base evals = thinking-mode k=16 evals of a176_base_eval.sh: eval/f_<MN>_base_<set> (MN = q17k | q8k).
usage: python a243_anchor_size.py MN CMD OUT     CMD = prep_mixed | build_all | pickb | summary   (all CPU)"""
import importlib.util, json, sys
from pathlib import Path

MODELS = {"q17k": "Qwen3-1.7B", "q8k": "Qwen3-8B"}
SET_NAMES = ("aime24", "aime25", "hmmt25", "aime26", "hmmt26")
E = "/hdd_data/seungpil/scratch/eval/"


def _load(name, fn):
    s = importlib.util.spec_from_file_location(name, Path(__file__).with_name(fn))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def setup(mn: str, out: Path):
    a239 = _load("a239", "a239_anchor_all.py")
    sets = {s: f"{E}f_{mn}_base_{s}" for s in SET_NAMES}
    for m in (a239.a238, a239.a238b.a238):          # a239 and a238b each hold their own a238 instance
        m.SETS, m.M4B = sets, MODELS[mn]
    a239.OLD = out / "mixed"
    return a239


def main(mn: str, cmd: str, out: Path) -> None:
    a239 = setup(mn, out)
    if cmd == "prep_mixed":                          # = a238 build + a238b build (selection only)
        a239.a238.build(out / "mixed")
        a239.a238b.build(out / "mixed")
    elif cmd == "build_all":
        a239.build(out / "all")
    elif cmd == "pickb":
        a239.pickb(out / "all")
    elif cmd == "summary":
        a239.a238.summary(out / "mixed")
        a239.a238b.merge(out / "mixed")
        a239.summary(out / "all")
        p = out / "all" / "summary.json"
        s = json.loads(p.read_text())
        s["design"]["model"] = f"{MODELS[mn]} (base, thinking mode MC_THINK=1)"
        s["design"]["base_evals"] = {k: v for k, v in a239.a238.SETS.items()}
        p.write_text(json.dumps(s, indent=1))
    else:
        raise SystemExit(f"unknown CMD {cmd}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], Path(sys.argv[3]))
