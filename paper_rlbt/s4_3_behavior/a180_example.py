# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a180_example.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""a180 (11-07, item 5d). (i) Escape continuations of the SAME base first attempt shown in data_shade_fig10.json (aime24:4, gold 110, X=134):
the a133 row (eval/a133_inject_m32768, max 32,768) whose prefix ends with the fig10 first_attempt_tail; excerpts of rl_base and RLBT
(f_TdecayB0_s3_step20) continuations (first 700 chars + the final-answer region) with final/fix/trunc, all k=4 samples.
(ii) Mean teacher signal (-PMI under the model before training; npz 'pmi' = log p_base(y|full) - log p_base(y|blind)) by token class
(a132 cls: 0 boundary 1 copy 2 confirm 3 reopen 4 other) for every eval/a132_pmi/*.npz; CI = problem-level bootstrap (pid), 1000 draws.
Out: paper/figures/data_1105/example_escape.json, paper/figures/data_1105/teacher_by_class.json"""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import json, os, random, sys
from pathlib import Path
import numpy as np
A = Path((_ROOT + "/scratch/analysis/u_checks_0925")); sys.path.insert(0, os.environ.get("RLBT_S42", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../s4_2_analysis")))
from a133_inject_wrong import rows_of  # noqa: E402
OUTD = Path(os.environ.get("RLBT_OUT_DIR", (_REPO + "/paper/figures/data_1105")))
INJ = Path((_ROOT + "/scratch/eval/a133_inject_m32768"))
CLS = ("boundary", "copy", "confirm", "reopen", "other")


def part1():
    f10 = json.load(open(A / "data_shade_fig10.json"))["rows"][0]
    rows = rows_of(2)                                  # a133 default --per 2: same row list/order as the inject files
    hit = [i for i, x in enumerate(rows) if x["pid"] == f10["pid"] and f10["first_attempt_tail"] in x["prefix"]]   # fig10 tail ends inside the box; the a133 prefix runs to the end of that line
    assert len(hit) == 1, hit
    i = hit[0]; x = rows[i]
    out = {"pid": x["pid"], "gold": x["gold"], "X": x["X"], "right": x["right"], "row_index": i, "prefix_tail": x["prefix"][-400:], "runs": {}}
    for run in ("rl_base", "f_TdecayB0_s3_step20"):
        L = [json.loads(l) for l in open(INJ / f"{run}.jsonl")][4 * i:4 * i + 4]
        assert all(r["pid"] == x["pid"] and r["X"] == x["X"] for r in L)
        out["runs"][run] = [{"final": r["final"], "fix": r["fix"], "trunc": r["trunc"], "n_tok": r["n_tok"],
                             "head": r["text"][:700], "tail": r["text"][-500:] if len(r["text"]) > 1200 else "",
                             "stored_chars": len(r["text"]), "note": "a133 stores only the first 4,000 chars of each continuation"} for r in L]
    (OUTD / "example_escape.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for run, L in out["runs"].items():
        print(run, [(r["final"], r["fix"], r["n_tok"]) for r in L])


def part2():
    res = {"spec": __doc__.split("(ii)")[1], "runs": {}}
    for f in sorted(Path((_ROOT + "/scratch/eval/a132_pmi")).glob("*.npz")):
        z = np.load(f); pid, pmi, cls = z["pid"], -z["pmi"].astype(np.float64), z["cls"]
        up = sorted(set(pid.tolist())); ix = {p: k for k, p in enumerate(up)}; pk = np.array([ix[p] for p in pid])
        S = np.zeros((len(up), 5)); N = np.zeros((len(up), 5))
        np.add.at(S, (pk, cls), pmi); np.add.at(N, (pk, cls), 1)
        rng = np.random.default_rng(0); B = 1000
        dr = rng.integers(0, len(up), (B, len(up)))
        bs = S[dr].sum(1) / np.maximum(N[dr].sum(1), 1)
        e = {}
        for c, name in enumerate(CLS):
            n = N[:, c].sum()
            e[name] = {"n_tokens": int(n), "mean_neg_pmi": float(S[:, c].sum() / max(n, 1)),
                       "ci": [float(np.percentile(bs[:, c], 2.5)), float(np.percentile(bs[:, c], 97.5))],
                       "share_neg_pmi_gt0": float((pmi[cls == c] > 0).mean()) if n else float("nan")}
        res["runs"][f.stem] = {"n_problems": len(up), "texts": "base-written (rl_base) texts" if "__on_rl_base" in f.stem else f"{f.stem}'s own test texts", **e}
        print(f.stem, " ".join(f"{k}={e[k]['mean_neg_pmi']:+.3f}[{e[k]['ci'][0]:+.2f},{e[k]['ci'][1]:+.2f}]" for k in CLS[1:]))
    (OUTD / "teacher_by_class.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    part1(); part2()
