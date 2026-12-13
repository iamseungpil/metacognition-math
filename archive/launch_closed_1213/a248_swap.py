"""a248 (12-05) swap test — does stage 1 learn "revise / keep" from the PROBLEM instead of reading the attempt?
Training file problems are mostly one-kind (wrong-only / right-only). We plant the opposite-kind first attempt
(from the wider pool) on the same problems and compare with unseen pool problems of matched difficulty.
  A seen-wrong       wrong-first rows of the training file, wrong-only problems
  B swapped-to-right right-first pool rows, same problems as A
  C seen-right       right-first rows of the training file, right-only problems
  D swapped-to-wrong wrong-first pool rows, same problems as C
  E unseen-wrong     wrong-first pool rows, problems not in the training file, matched to D on pool wrong share
  F unseen-right     right-first pool rows, problems not in the training file, matched to B on pool wrong share
usage:  a248_swap.py build [N]      (CPU) -> eval/swap_sel/{selection.json,cells.json,prompt_check.txt}
        a248_swap.py agg            -> eval/swap_sel/table.{txt,json} from eval/swap_{base,rlbt20,cont60}/texts.jsonl"""
import json, os, random, sys
from collections import defaultdict
from pathlib import Path

D = Path("/hdd_data/seungpil/scratch"); SEL = D / "eval/swap_sel"
TRAIN = D / "data/mc_pfx_hedge_route.parquet"; POOL = D / "data/mc_pfx_commit_dapo_screen_plain_long9000.parquet"
BASE = D / "models/Qwen3-4B-Instruct-2507"; MODELS = ("base", "rlbt20", "cont60"); CELLS = "ABCDEF"


def load(path):
    import pandas as pd
    df = pd.read_parquet(path)
    return [dict(problem=q, gold=str(g), prompt=list(m), **{k: e[k] for k in ("problem_uid", "pfx_id", "prefix", "first_answer", "label")},
                 fw=bool(e["first_wrong"]), sw=float(e.get("sample_weight") or 0.0)) for q, g, m, e in
            zip(df["problem"], df["gold"], df["prompt"], df["extra_info"])]


def pick(rows, key):  # deterministic: one row per problem, seeded by the cell + problem
    rows = sorted(rows, key=lambda r: r["pfx_id"]); return random.Random(f"{key}").choice(rows)


def build(n):
    tr, po = load(TRAIN), load(POOL)
    tby, pby = defaultdict(list), defaultdict(list)
    for r in tr: tby[r["problem_uid"]].append(r)
    for r in po: pby[r["problem_uid"]].append(r)
    tw = {u: sum(r["sw"] for r in v) for u, v in tby.items()}                       # how often stage 1 saw the problem
    pfw = {u: sum(r["fw"] for r in v) / len(v) for u, v in pby.items()}             # difficulty proxy (pool wrong share)
    kinds = lambda v: {r["fw"] for r in v}  # noqa: E731
    wo = [u for u, v in tby.items() if kinds(v) == {True} and any(not r["fw"] for r in pby[u])]
    ro = [u for u, v in tby.items() if kinds(v) == {False} and any(r["fw"] for r in pby[u])]
    wo = sorted(wo, key=lambda u: (-tw[u], u))[:n]; ro = sorted(ro, key=lambda u: (-tw[u], u))[:n]
    cells = {"A": [max(tby[u], key=lambda r: (r["sw"], r["pfx_id"])) for u in wo],
             "B": [pick([r for r in pby[u] if not r["fw"]], f"B{u}") for u in wo],
             "C": [max(tby[u], key=lambda r: (r["sw"], r["pfx_id"])) for u in ro],
             "D": [pick([r for r in pby[u] if r["fw"]], f"D{u}") for u in ro]}
    unseen = sorted(set(pby) - set(tby))

    def matched(targets, want_fw, tag):  # nearest unused unseen problem by pool wrong share, one per target
        cand, out = [u for u in unseen if any(r["fw"] == want_fw for r in pby[u])], []
        for t in targets:
            u = min(cand, key=lambda x: (abs(pfw[x] - pfw[t]), random.Random(f"{tag}{x}").random()))
            cand.remove(u); out.append(pick([r for r in pby[u] if r["fw"] == want_fw], f"{tag}{u}"))
        return out
    cells["E"] = matched(ro, True, "E"); cells["F"] = matched(wo, False, "F")
    sel, meta = [], {}
    for c in CELLS:
        for r in cells[c]:
            u = r["problem_uid"]
            sel.append(dict(pid=len(sel), uid=f"{c}:{u}", problem=r["problem"], gold=r["gold"], prefix=r["prefix"],
                            pfx_id=r["pfx_id"], first_correct=not r["fw"], cell=c))
        meta[c] = dict(n=len(cells[c]), n_problems=len({r["problem_uid"] for r in cells[c]}),
                       first_wrong=sum(r["fw"] for r in cells[c]),
                       train_weight=round(sum(tw.get(r["problem_uid"], 0) for r in cells[c]) / len(cells[c]), 3),
                       pool_wrong_share=round(sum(pfw[r["problem_uid"]] for r in cells[c]) / len(cells[c]), 3),
                       prefix_chars=round(sum(len(r["prefix"]) for r in cells[c]) / len(cells[c])))
    assert len({s["pfx_id"] for s in sel if s["cell"] in "AC"}) == 2 * n and all(s["gold"] for s in sel)
    assert not ({s["uid"][2:] for s in sel if s["cell"] in "EF"} & set(tby)), "E/F leak into training problems"
    SEL.mkdir(parents=True, exist_ok=True)
    (SEL / "selection.json").write_text(json.dumps(sel, ensure_ascii=False))
    (SEL / "cells.json").write_text(json.dumps(dict(n_per_cell=n, train=str(TRAIN), pool=str(POOL), cells=meta,
                                                    available=dict(A_B=len([u for u, v in tby.items() if kinds(v) == {True}]),
                                                                   C_D=len([u for u, v in tby.items() if kinds(v) == {False}]))), indent=1))
    print(json.dumps(meta))
    prompt_check(sel, {r["pfx_id"]: r for r in tr + po})


def prompt_check(sel, by_pfx):
    """trainer side = chat template of the parquet `prompt` messages (tokens) + prefix tokens (mc.trainer.PrefixAgentLoop);
    probe side = tokens of ctx.turn1_prompt(problem) + prefix as one string (mc.probe -> vLLM). Must be equal for every row."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    os.environ.setdefault("PROMPT_VARIANT", "plain"); os.environ.setdefault("MC_THINK", "0")
    from transformers import AutoTokenizer
    from mc import context as ctx
    tok = AutoTokenizer.from_pretrained(BASE); bad, lines = 0, []
    for s in sel:
        r = by_pfx[s["pfx_id"]]
        t_ids = tok.apply_chat_template(r["prompt"], add_generation_prompt=True, tokenize=True)
        t_ids = t_ids["input_ids"] if hasattr(t_ids, "keys") else t_ids          # newer transformers return a BatchEncoding
        tr_ids = list(t_ids) + tok.encode(r["prefix"], add_special_tokens=False)
        text = ctx.turn1_prompt(tok, s["problem"], ctx.head_variant()) + s["prefix"]
        pr_ids = tok(text).input_ids
        bad += tr_ids != pr_ids
        if s["pid"] == 0:
            lines += ["=== row pid 0 (cell A) trainer-side decoded ===", tok.decode(tr_ids)[:1500],
                      "=== probe-side text ===", text[:1500], f"=== equal tokens: {tr_ids == pr_ids} (n={len(tr_ids)}) ==="]
    lines.append(f"rows with trainer != probe prompt tokens: {bad} / {len(sel)}")
    (SEL / "prompt_check.txt").write_text("\n".join(lines)); print("\n".join(lines[-2:]))


def agg():
    sel = {s["pid"]: s for s in json.loads((SEL / "selection.json").read_text())}
    out, txt = {}, []
    for m in MODELS:
        f = D / f"eval/swap_{m}/texts.jsonl"
        if not f.is_file():
            txt.append(f"[{m}] not run"); continue
        by = defaultdict(lambda: defaultdict(list))
        for l in open(f):
            r = json.loads(l); by[sel[int(r["pid"])]["cell"]][int(r["pid"])].append(r)
        res = {}
        for c in CELLS:
            rows = [x for v in by[c].values() for x in v]; ch = [x for x in rows if x["revised"]]
            per = {p: dict(acc=sum(x["final_correct"] for x in v) / len(v), chg=sum(bool(x["revised"]) for x in v) / len(v)) for p, v in by[c].items()}
            res[c] = dict(n_rows=len(by[c]), acc=round(sum(x["final_correct"] for x in rows) / max(len(rows), 1), 3),
                          changed=round(len(ch) / max(len(rows), 1), 3),
                          acc_if_changed=round(sum(x["final_correct"] for x in ch) / len(ch), 3) if ch else None,
                          tok=round(sum(x["n_tok"] for x in rows) / max(len(rows), 1)), cut=round(sum(x["trunc"] for x in rows) / max(len(rows), 1), 3),
                          _per=per)
        rng = random.Random(0)
        pk = {"acc": "acc", "changed": "chg"}
        diff = lambda a, b, k: dict(diff=round(res[a][k] - res[b][k], 3),  # noqa: E731  independent problem bootstrap per cell
                                    ci95=_dboot([x[pk[k]] for x in res[a]["_per"].values()], [x[pk[k]] for x in res[b]["_per"].values()], rng))
        con = {"changed B-F (memorising -> >0)": diff("B", "F", "changed"), "acc D-E (memorising -> <0)": diff("D", "E", "acc"),
               "changed A-E (wrong seen vs unseen)": diff("A", "E", "changed"), "changed C-F (right seen vs unseen)": diff("C", "F", "changed"),
               "acc B-C (right on wrong-only vs right-only problems)": diff("B", "C", "acc")}
        out[m] = dict(cells={c: {k: v for k, v in res[c].items() if k != "_per"} for c in CELLS}, contrasts=con)
        txt.append(f"[{m}]  cell  rows  acc    changed  acc|chg  tok    cut")
        for c in CELLS:
            r = out[m]["cells"][c]
            txt.append(f"        {c}  {r['n_rows']:5d}  {r['acc']:.3f}  {r['changed']:.3f}    {r['acc_if_changed'] if r['acc_if_changed'] is not None else '-':<7}  {r['tok']:5d}  {r['cut']:.3f}")
        txt += [f"        {k}: {v['diff']:+.3f}  CI95 {v['ci95']}" for k, v in con.items()]
    (SEL / "table.json").write_text(json.dumps(out, indent=1)); (SEL / "table.txt").write_text("\n".join(txt) + "\n"); print("\n".join(txt))


def _dboot(a, b, rng, reps=4000):
    bs = sorted(sum(rng.choice(a) for _ in a) / len(a) - sum(rng.choice(b) for _ in b) / len(b) for _ in range(reps))
    return [round(bs[int(.025 * reps)], 3), round(bs[int(.975 * reps)], 3)]


if __name__ == "__main__":
    build(int(sys.argv[2]) if len(sys.argv) > 2 else 50) if sys.argv[1] == "build" else agg()
