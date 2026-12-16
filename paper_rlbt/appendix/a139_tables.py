# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a139_tables.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""a139 stage 2: render tables from data_behaviour_1030.json (imported by a139_report.py)."""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import json
D = json.load(open((_REPO + "/paper/figures/data_behaviour_1030.json")))
R = D["runs"]; BS = D["bootstrap"]; B = "f_TdecayB_s3_step20"
SHORT = {"rl_base": "기준(훈련 전)", "f_hedgeC_s3_step20": "대조 GRPO s3", "f_hedgeC_s5_step20": "대조 GRPO s5",
         "f_TdecayS_s3_step20": "S(교사가 첫 시도를 봄)", "f_TdecayEB_s3_step20": "EB(눈 가린 교사+쪽지)", "f_TdecayB_s3_step20": "**B(제안)**",
         "rl_sft_pair_s3": "Pair-SFT", "f_pub_sdpo_s3_step20": "SDPO 20(옛 설정)", "f_pub_sdpo_s3_step60": "SDPO 60(옛 설정)",
         "f_pub_rlsd_s3_step20": "RLSD 20(옛 설정)"}
runs = [r for r in SHORT if r in R]
def P(r): return R[r]["pooled"]
def pc(x, d=1): return f"{100*x:.{d}f}"
def tbl(head, rows):
    o = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|"]
    o += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(o)
def t1():
    return tbl(["모델", "정확도 %", "평균 토큰", "잘림 %", "AIME24 %", "AIME25 %", "HMMT25 %"],
               [[SHORT[r], pc(P(r)["acc"]), f"{P(r)['mean_tok']:.0f}", pc(P(r)["trunc"]),
                 *[pc(R[r]["per_bench"][b]["acc"]) for b in D["bench"]]] for r in runs])
def t2():
    return tbl(["모델", "첫 박스 %", "마지막 박스 %", "차이 %p", "박스 2개 이상 행", "답이 바뀐 행", "바뀐 비율 %", "틀림→맞음", "맞음→틀림", "박스 없는 행"],
               [[SHORT[r], pc(P(r)["first_acc"]), pc(P(r)["acc"]), f"{100*P(r)['final_minus_first']:.2f}", P(r)["multi"], P(r)["revised"],
                 pc(P(r)["revised_rate_of_multi"]), P(r)["w2r"], P(r)["r2w"], P(r)["nobox"]] for r in runs])
def t3():
    return tbl(["모델", "박스 평균", "박스 중앙값", "박스 90분위", "1개 %", "2~5개 %", "6개 이상 %", "2개 이상 %"],
               [[SHORT[r], f"{P(r)['boxes_mean']:.1f}", f"{P(r)['boxes_median']:.0f}", f"{P(r)['boxes_p90']:.0f}", pc(P(r)["boxes_1_share"]),
                 pc(P(r)["boxes_2to5_share"]), pc(P(r)["boxes_gt5_share"]), pc(P(r)["boxes_ge2_share"])] for r in runs])
def t4():
    return tbl(["모델", "첫 박스 앞 (1k 토큰당)", "첫 박스 뒤 (1k 토큰당)", "뒤/앞"],
               [[SHORT[r], f"{P(r)['recheck_before_total_per1k']:.2f}", f"{P(r)['recheck_after_total_per1k']:.2f}",
                 f"{P(r)['recheck_after_total_per1k']/P(r)['recheck_before_total_per1k']:.2f}"] for r in runs])
def t4s(side):
    keys = list(D["patterns"])
    return tbl(["모델"] + keys, [[SHORT[r]] + [f"{P(r)[f'recheck_{side}_per1k'][k]:.2f}" for k in keys] for r in runs])
def t5():
    return tbl(["모델", "첫 박스 위치 중앙값 (길이 비율)", "첫 박스 위치 중앙값 (토큰)", "첫 박스 뒤 꼬리 평균 (토큰)", "평균 토큰"],
               [[SHORT[r], f"{P(r)['first_box_pos_share_median']:.3f}", f"{P(r)['first_box_pos_tok_median']:.0f}",
                 f"{P(r)['tail_tok_after_first_box_mean']:.0f}", f"{P(r)['mean_tok']:.0f}"] for r in runs])
def t6():
    ks = ["1", "2", "4", "8", "16"]
    return tbl(["모델"] + [f"maj@{k} % (토큰)" for k in ks],
               [[SHORT[r]] + [f"{pc(P(r)['maj'][k]['acc'])} ({P(r)['maj'][k]['tok_per_problem']/1000:.0f}k)" for k in ks] for r in runs])
def budget(b):
    out = {}
    for r in runs:
        c = [(v["acc"], int(k)) for k, v in P(r)["maj"].items() if v["tok_per_problem"] <= b]
        out[r] = max(c) if c else None
    return out
def t6b():
    bs = [40000, 80000, 160000]; bb = {b: budget(b) for b in bs}
    return tbl(["모델"] + [f"토큰 {b//1000}k 이하: 정확도 % (k)" for b in bs],
               [[SHORT[r]] + [(f"{pc(bb[b][r][0])} ({bb[b][r][1]})" if bb[b][r] else "-") for b in bs] for r in runs])
def t7():
    rows = []
    for r in runs:
        if r == B: continue
        f, s = BS[r]["final"], BS[r]["first"]
        rows.append([SHORT[r], f"{100*f['diff']:+.1f}", f"[{100*f['lo']:+.1f}, {100*f['hi']:+.1f}]", f"{f['wins']}/{f['losses']}/{f['ties']}",
                     f"{100*s['diff']:+.1f}", f"[{100*s['lo']:+.1f}, {100*s['hi']:+.1f}]", f"{s['wins']}/{s['losses']}/{s['ties']}"])
    return tbl(["B 대 (상대)", "마지막 박스 차이 %p", "95% 구간", "이김/짐/비김", "첫 박스 차이 %p", "95% 구간", "이김/짐/비김"], rows)
if __name__ == "__main__":
    for f in (t1, t2, t3, t4, lambda: t4s("before"), lambda: t4s("after"), t5, t6, t6b, t7):
        print(f(), "\n")
