"""a250 (12-05) a132 PMI map on the 5 test sets, for the current setting (fig:pmi, fig:example c, 'leans less' by class, pre-answer entropy).
No new logic: loads a132_pmi_map.py unchanged and swaps only (1) BENCH -> 5 sets, (2) the text source = the base model's own k=16 test
solutions (rl_base_<set> for aime24/aime25/hmmt25, f_base_q4_<set> for aime26/hmmt26; a132 A132_TEXTS=rl_base semantics), (3) output dir.
Model = A250_MODEL (merged path) or a132.model_path(RUN).
usage: a250_pmi5.py RUN [--per 4] [--dry N]   -> /hdd_data/seungpil/scratch/eval/a250_pmi5/<RUN>__on_base5.{json,npz}"""
import argparse, importlib.util, json, os, sys

REPO = "/home/ubuntu/seungpil/metacognition-math"
sys.path.insert(0, REPO)
E = "/hdd_data/seungpil/scratch/eval"; OUT = f"{E}/a250_pmi5"
TEXTS = {"aime24": "rl_base_aime24", "aime25": "rl_base_aime25", "hmmt25": "rl_base_hmmt25", "aime26": "f_base_q4_aime26", "hmmt26": "f_base_q4_hmmt26"}
PROBS = {b: f"f_TdecayB0r_s3_step20_{b}" for b in TEXTS}      # any run with a meta.json; datasets checked equal to f_Tdecay_s3_step20 / f_base_q4

_s = importlib.util.spec_from_file_location("a132", f"{REPO}/scripts/launch/a132_pmi_map.py")
A = importlib.util.module_from_spec(_s); _s.loader.exec_module(A)


def answers(_run):
    from mc.rollout import load_problems
    for b, d in TEXTS.items():
        probs = load_problems(json.load(open(f"{E}/{PROBS[b]}/meta.json"))["dataset"])
        for ln in open(f"{E}/{d}/texts.jsonl"):
            r = json.loads(ln); i = int(r["problem_id"])
            yield dict(pid=f"{b}:{i}", problem=probs[i]["problem"], gold=str(r["gold"]), text=str(r.get("text") or ""))


A.BENCH = tuple(TEXTS); A.answers = answers

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--per", type=int, default=4); ap.add_argument("--dry", type=int, default=0)
    a = ap.parse_args()
    import numpy as np
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(A.BASE)
    rows = A.rows_of("base5", tok, a.per)
    if a.dry:
        from collections import Counter
        print("rows per set:", dict(Counter(r["pid"].split(":")[0] for r in rows)))
        for r in rows[:a.dry]:
            print(f"--- {r['pid']} window {len(r['cont'])} | full {len(r['full'])} blind {len(r['blind'])} cls {Counter(r['cls'])}\n"
                  f"FULL tail|cont: {tok.decode(r['full'][-40:])!r} || {tok.decode(r['cont'][:40])!r}\nBLIND tail: {tok.decode(r['blind'][-30:])!r}")
        sys.exit(f"dry run: {len(rows)} rows")
    mp = os.environ.get("A250_MODEL") or A.model_path(a.run)
    c, pre = A.token_stats(rows, mp)
    res = {**A.summarize(c), **A.summarize_pre(pre)}; res.update(run=a.run, n_rows=len(rows), model=mp, texts=TEXTS)
    tag = f"{a.run}__on_base5"; os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(f"{OUT}/{tag}.json", "w"), indent=1)
    pid = np.array([r["pid"] for r in rows])
    np.savez_compressed(f"{OUT}/{tag}.npz", pid=pid[c["row"]], pmi=c["pmi"].astype(np.float32), pmi_run=c["pmi_run"].astype(np.float32),
                        dH=(c["H_run"] - c["H_base"]).astype(np.float32), dlogp=c["dlogp"].astype(np.float32), H_base=c["H_base"].astype(np.float32),
                        cls=c["cls"], off=c["pos"].astype(np.int16), pre_pid=pid[pre["row"]] if len(pre) else np.array([]),
                        pre_off=pre["pos"].astype(np.int16) if len(pre) else np.array([]),
                        pre_dH=(pre["H_run"] - pre["H_base"]).astype(np.float32) if len(pre) else np.array([]))
    print("[a250_pmi5]", a.run, {k: round(v, 4) if isinstance(v, float) else v for k, v in res.items() if not isinstance(v, (list, str, dict))}, flush=True)
