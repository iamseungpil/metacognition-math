# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a180_ctrl0_row.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""a180 (11-07, item 5e): tab:words/behavior/first row for GRPO (first-attempt continuation) at its chosen step 100 (f_Ctrl0_s3_step100),
same scripts/definitions as best_step_1105 (a139_behaviour.py pooled + best_step_1105/words_best.py 'paper' regexes + make_tables.boxed_stats).
Reproduction check: f_Ctrl0_s3_step20 and f_TdecayB0_s3_step20 recomputed here must equal best_step_1105/ctrl0_20_row.json and the RLBT table row.
Out: ctrl0_100_1107/ctrl0_rows.json + paper/figures/data_1105/behaviour_ctrl0_100.json"""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import json, sys
import os; sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO))
from mc.grade import boxed_spans
O = (_ROOT + "/scratch/analysis/u_checks_0925/ctrl0_100_1107"); E = (_ROOT + "/scratch/eval")
B = json.load(open(f"{O}/data_behaviour_ctrl0.json")); W = json.load(open(f"{O}/words_ctrl0.json"))
out = {}
for r in ("f_TdecayB0_s3_step20", "f_Ctrl0_s3_step20", "f_Ctrl0_s3_step100"):
    P = B["runs"][r]["pooled"]; nb = ch = 0
    for b in B["bench"]:
        for l in open(f"{E}/{r}_{b}/texts.jsonl"):
            sp = boxed_spans(json.loads(l)["text"])
            if sp: nb += 1; ch += sp[0][0] != sp[-1][0]
    out[r] = dict(acc=P["acc"], first_pos=P["first_box_pos_tok_median"], checks=sum(P["recheck_before_counts"].values()) / nb,
                  per1k=P["recheck_before_total_per1k"], first_acc=P["first_acc"], gain=P["acc"] - P["first_acc"], changed=ch / nb,
                  confirm=W["runs"][r]["paper_confirm_per_sol"], reopen=W["runs"][r]["paper_reopen_per_sol"], mean_tok=P["mean_tok"], trunc=P["trunc"],
                  first_minus_RLBT_boot=B.get("bootstrap", {}).get(r, {}).get("first"), final_minus_RLBT_boot=B.get("bootstrap", {}).get(r, {}).get("final"))
old = json.load(open((_ROOT + "/scratch/analysis/u_checks_0925/best_step_1105/ctrl0_20_row.json")))
for k in ("first_pos", "checks", "per1k", "first_acc", "gain", "changed", "acc"):
    assert abs(old[k] - out["f_Ctrl0_s3_step20"][k]) < 1e-9, (k, old[k], out["f_Ctrl0_s3_step20"][k])
R = out["f_TdecayB0_s3_step20"]   # table row: 5.4 5.3 17.9k 44.3 2.5 54.2 +2.8 9
assert (round(R["confirm"], 1), round(R["reopen"], 1), round(R["checks"], 1), round(R["per1k"], 1), round(100 * R["first_acc"], 1), round(100 * R["gain"], 1)) == (5.4, 5.3, 44.3, 2.5, 54.2, 2.8), R
json.dump(out, open(f"{os.environ.get('RLBT_OUT_DIR', O)}/ctrl0_rows.json", "w"), indent=1)
json.dump({"_doc": __doc__, "rows": out}, open(os.environ.get("RLBT_OUT", (_REPO + "/paper/figures/data_1105/behaviour_ctrl0_100.json")), "w"), indent=1)
for r, v in out.items():
    print(f"{r:22s} conf {v['confirm']:.1f} reopen {v['reopen']:.1f} pos {v['first_pos']/1000:.1f}k checks {v['checks']:.1f} per1k {v['per1k']:.1f} "
          f"first {100*v['first_acc']:.1f} gain {100*v['gain']:+.1f} changed {100*v['changed']:.0f} final {100*v['acc']:.1f} | first-RLBT boot {v['first_minus_RLBT_boot']}")
