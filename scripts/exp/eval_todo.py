"""Write the list of evaluations that are still missing, for scripts/slurm/node.sh eval:LIST.
usage: eval_todo.py OUT.tsv [--texts] [--think] [--samples 4|16] [--sets aime24,...] [--steps 20,60,...] [--models SUBSTRING,...]
Models: every downloaded or trained model (merged folders, kept RLBT steps, control checkpoints). Done = a summary.json in <eval> or in <keep>/reference_eval;
--texts = the answers must be there too (needed by every analysis; the downloaded results hold accuracies only). --think = thinking runs (folder tag t).
Order: step 200 first, then 100, 60, 20, then the other steps. Lines: NAME MODEL_DIR SAMPLES SET."""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.exp.paths import P

SETS = "aime24,aime25,aime26,hmmt25,hmmt26"
RUN = {"RLBT_v1_cont_coef1to025": "W_rlbt_s3", "RLBT_v2_mix_decay30_to_grpo": "Wmix_rlbt_s3", "RLBT_v3_2stage_v1step20_then_grpo": "pub_W2s_grpo_s3",
       "RLSD": "pub_W200_rlsd_paper_s3", **{a: "pub_W200_%s_s3" % a.lower() for a in ("GRPO", "RLRT", "SDPO", "OPSD")}}


def models() -> dict:
    """{NAME_stepN: model folder or raw actor folder}; only complete downloads."""
    hf, out = Path(P["keep"]) / "hf_ckpt", {}
    for d in hf.glob("raw_fp32/*/step_*"):
        actor = d / "actor" if (d / "actor").is_dir() else d
        out["%s_step%d" % (RUN[d.parent.name], int(d.name[5:]))] = actor
    for d in Path(P["ckpt_rlbt"]).glob("*_step*/.kept"):
        out[d.parent.name] = d.parent / "actor"
    for d in Path(P["ckpt_pub"]).glob("*/global_step_*/actor"):
        out["pub_%s_step%s" % (d.parents[1].name, d.parent.name[12:])] = d
    for d in hf.glob("*_step*"):
        out[d.name] = d
    return {n: d for n, d in out.items() if d.is_dir() and "_smoke" not in n and not any(d.rglob("*.part"))
            and (any(d.glob("*.safetensors")) or any(d.glob("model_world_size_*.pt")))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--sets", default=SETS)
    ap.add_argument("--steps", default="")
    ap.add_argument("--models", default="")
    ap.add_argument("--texts", action="store_true"); ap.add_argument("--think", action="store_true")   # noqa: E702
    a = ap.parse_args()
    steps, names = {int(s) for s in a.steps.split(",") if s}, [s for s in a.models.split(",") if s]
    tag = ("f" if a.samples == 16 else "f%d" % a.samples) + "bb" + "t" * a.think
    step = lambda n: int(re.search(r"_step(\d+)$", n)[1])   # noqa: E731
    first = {200: 0, 100: 1, 60: 2, 20: 3}
    lines = []
    for n, d in sorted(models().items(), key=lambda x: (first.get(step(x[0]), 4), step(x[0]), x[0])):
        if (steps and step(n) not in steps) or (names and not any(s in n for s in names)):
            continue
        for s in a.sets.split(","):
            if not any(all((r / f"{tag}_{n}_{s}" / f).exists() for f in ["summary.json"] + ["texts.jsonl"] * a.texts) for r in (Path(P["eval"]), Path(P["keep"]) / "reference_eval")):
                lines.append(f"{n} {d} {a.samples} {s}")
    Path(a.out).write_text("".join(x + "\n" for x in lines))
    print(f"{len(lines)} evaluations, {len({x.split()[0] for x in lines})} models -> {a.out}")


if __name__ == "__main__":
    main()
