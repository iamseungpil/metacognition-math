# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/best_step_1105/make_tables.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""Merge a139/a146/words outputs into one JSON + markdown tables (best-step comparison, 11-05)."""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import json, sys
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
O = (_ROOT + "/scratch/analysis/u_checks_0925/best_step_1105")
B = json.load(open(f"{O}/data_behaviour_best.json")); W = json.load(open(f"{O}/data_words_best.json"))
LC = json.load(open(f"{O}/data_lencontrol_best.json"))
ROWS = [("Before training", "rl_base", "-"), ("Pair-SFT", "f_pairshr_s3_step92", 92),
        ("GRPO (full solution)", "f_pub_grpo_s3_step100", 100),
        ("GRPO (first-attempt continuation) [OLD version hedgeC, -0.5 on cut]", "f_hedgeC_s3_step100", 100),
        ("RLSD", "f_pub_rlsd_paper_s3_step100", 100), ("SDPO", "f_pub_sdpo_ema_s3_step20", 20),
        ("RLRT", "f_pub_rlrt_s3_step60", 60), ("RLBT (ours)", "f_TdecayB0_s3_step20", 20), ("RLBT (ours), step 40", "f_TdecayB0_s3_step40", 40)]
sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO))
from mc.grade import boxed_spans
def boxed_stats(r):
    """paper definitions (verified on 11-04 table): denominators = solutions with >=1 \\boxed; changed = raw first-box string != last-box string"""
    nb = ch = 0
    for b in B["bench"]:
        for l in open((_ROOT + f"/scratch/eval/{r}_{b}/texts.jsonl")):
            sp = boxed_spans(json.loads(l)["text"])
            if sp: nb += 1; ch += sp[0][0] != sp[-1][0]
    return nb, ch
beh, words, budget = {}, {}, {}
for lab, r, st in ROWS:
    P = B["runs"][r]["pooled"]; n = P["n"]
    nb, ch = boxed_stats(r); chk_before = sum(P["recheck_before_counts"].values()) / nb
    beh[lab] = dict(run=r, step=st, acc=P["acc"], first_box_pos_tok_median=P["first_box_pos_tok_median"], check_words_before_per_sol=chk_before,
                    check_per1k_before=P["recheck_before_total_per1k"], first_acc=P["first_acc"], later_gain=P["acc"] - P["first_acc"],
                    changed_share=ch / nb, n_boxed=nb, mean_tok=P["mean_tok"], trunc=P["trunc"])
    w = W["runs"][r]; words[lab] = dict(run=r, confirm=w["paper_confirm_per_sol"], reopen=w["paper_reopen_per_sol"],
                                        confirm_caption_regex=w["caption_confirm_per_sol"], reopen_caption_regex=w["caption_reopen_per_sol"])
    maj = P["maj"]
    V = []
    for b in (40000, 80000, 160000):
        c = [(v["acc"], int(k)) for k, v in maj.items() if v["tok_per_problem"] <= b]; V.append(round(100 * max(c)[0], 1) if c else None)
    budget[lab] = dict(run=r, V_acc_at_40k_80k_160k=V, maj=maj,
                       C_acc_at_cap=dict(zip(map(str, LC["caps"]), LC["runs"][r]["acc_at_cap"])) if r in LC["runs"] else None)
out = {"_doc": "Best-step comparison (11-05). behaviour = a139_behaviour.py (A139_REF=f_TdecayB0_s3_step20) pooled over aime24/aime25/hmmt25, 1440 sols; "
       "check words = 10 a139 patterns before first \\boxed, per boxed solution and per 1k pooled tokens; changed = raw first-box != last-box string, share of boxed solutions (both reproduce the 11-04 tab:behavior exactly); "
       "later_gain = final acc - first-box acc. words = scratchpad words.py regexes (reproduce current tab:words) + caption-exact variant. "
       "budget V = a139_tables.budget() (best maj@k with k*mean_tok <= 40k/80k/160k); C = a146 acc_at_cap. GRPO first-attempt continuation uses OLD hedgeC (f_Ctrl0_s3_step100 not evaluated).",
       "behaviour": beh, "words": words, "budget": budget, "bootstrap_vs_RLBT20": B["bootstrap"], "vs_forcing_line": {r: v.get("vs_forcing_line") for r, v in LC["runs"].items()}}
json.dump(out, open(f"{os.environ.get('RLBT_OUT_DIR', O)}/best_step_1105.json", "w"), indent=1)
md = ["## tab:behavior at best steps", "", "| Method | step | first-answer pos | checks before /sol | checks /1k | first-ans acc % | later gain %p | changed % | final acc % |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for l, v in beh.items():
    md.append(f"| {l} | {v['step']} | {v['first_box_pos_tok_median']/1000:.1f}k | {v['check_words_before_per_sol']:.1f} | {v['check_per1k_before']:.1f} | {100*v['first_acc']:.1f} | {100*v['later_gain']:+.1f} | {100*v['changed_share']:.0f} | {100*v['acc']:.1f} |")
md += ["", "## tab:words at best steps (after first answer, per solution)", "", "| Method | confirming | reopening | (caption-exact regex: conf / reopen) |", "|---|---:|---:|---:|"]
for l, v in words.items():
    md.append(f"| {l} | {v['confirm']:.1f} | {v['reopen']:.1f} | {v['confirm_caption_regex']:.1f} / {v['reopen_caption_regex']:.1f} |")
caps = LC["caps"]; sel = [2000, 6000, 10000, 16000, 24000, 38912]
md += ["", "## fig:budget (a) majority-vote acc % at test-token budget 40k / 80k / 160k per problem; (b) acc % at per-solution cap", "",
       "| Method | 40k | 80k | 160k | " + " | ".join(f"cap {c//1000}k" if c != 38912 else "cap 38912" for c in sel) + " |", "|---|" + "---:|" * (3 + len(sel))]
for l, v in budget.items():
    C = v["C_acc_at_cap"] or {}
    md.append(f"| {l} | " + " | ".join(str(x) for x in v["V_acc_at_40k_80k_160k"]) + " | " + " | ".join(f"{100*C[str(c)]:.1f}" if str(c) in C else "-" for c in sel) + " |")
open(f"{os.environ.get('RLBT_OUT_DIR', O)}/best_step_1105.md", "w").write("\n".join(md) + "\n"); print("\n".join(md))
