"""a250 (12-05) fig:behavior rows on the 5 test sets for the current models (CPU). Same definitions as a180_ctrl0_row.py:
a139_behaviour.py (run unchanged except BENCH and the base-model text dirs) + best_step_1105/words_best.py 'paper' regexes + make_tables.boxed_stats.
Row: confirm / reopen words per solution after the first \\boxed, first-box position (median tokens), checking words before it per boxed solution,
first-answer accuracy, final accuracy, changed share (first box string != last box string, over solutions with a box).
usage: a250_behavior5.py [--check]   --check = 3-set recomputation of f_TdecayB0_s3_step20, must give the paper row (5.4 5.3 44.3 54.2)
-> /hdd_data/seungpil/scratch/analysis/a250_sec4/behavior5.json (+ a139 raw output behavior5_a139.json)"""
import json, os, re, sys

REPO = "/home/ubuntu/seungpil/metacognition-math"; sys.path.insert(0, REPO)
from mc.grade import boxed_spans  # noqa: E402

E = "/hdd_data/seungpil/scratch/eval"; O = "/hdd_data/seungpil/scratch/analysis/a250_sec4"
CHECK = "--check" in sys.argv
SETS = ["aime24", "aime25", "hmmt25"] if CHECK else ["aime24", "aime25", "hmmt25", "aime26", "hmmt26"]
RUNS = ["f_TdecayB0_s3_step20"] if CHECK else [
    "rl_base", "f_TdecayB0r_s3_step20", "f_Q2C_grpo20k_s3_step20", "f_pub_r20kw_rlrt_s3_step20", "f_pub_r20kw_rlrt_s3_step60",
    "f_pub_r20kw_grpo_s3_step20", "f_pub_r20kw_grpo_s3_step100", "f_Ctrl0W20_s3_step20", "f_Ctrl0W20_s3_step80",
    "f_TdecayS0W20_s3_step20", "f_TdecayEB0W20_s3_step20"]
REF = RUNS[0] if CHECK else "f_TdecayB0r_s3_step20"
TAG = "behavior3_check" if CHECK else "behavior5"


def path(run, b):
    if run == "rl_base" and b in ("aime26", "hmmt26"):
        return f"{E}/f_base_q4_{b}/texts.jsonl"
    return f"{E}/{run}_{b}/texts.jsonl"


os.makedirs(O, exist_ok=True)
src = open(f"{REPO}/scripts/launch/a139_behaviour.py").read()
old_b, old_p = 'BENCH = ["aime24", "aime25", "hmmt25"]', 'p = f"{E}/{run}_{b}/texts.jsonl"'
assert src.count(old_b) == 1 and src.count(old_p) == 1
src = src.replace(old_b, f"BENCH = {SETS!r}").replace(old_p, "p = _a250_path(run, b)")
os.environ.update(A139_RUNS=" ".join(RUNS), A139_REF=REF, A139_OUT=f"{O}/{TAG}_a139.json")
exec(compile(src, "a139_behaviour.py(a250)", "exec"), {"__name__": "a139", "_a250_path": path})
B = json.load(open(f"{O}/{TAG}_a139.json"))

CONF = re.compile(r"\b(yes|correct|consistent|confirm(?:s|ed)?|matches|verified|indeed|so the answer is)\b", re.I)          # words_best 'paper'
REOP = re.compile(r"\b(wait|alternatively|recompute|recalculate|another (?:approach|way)|let me (?:re-?)?(?:compute|calculate|check|try)|actually|hmm|but is (?:this|that))\b", re.I)
out = {}
for r in RUNS:
    if r not in B["runs"]:
        print("missing", r); continue
    P = B["runs"][r]["pooled"]; n = nb = ch = nc = nr = 0
    for b in SETS:
        for l in open(path(r, b)):
            t = json.loads(l).get("text") or ""; n += 1; sp = boxed_spans(t)
            if sp: nb += 1; ch += sp[0][0] != sp[-1][0]
            i = t.find("\\boxed")
            if i >= 0: nc += len(CONF.findall(t[i:])); nr += len(REOP.findall(t[i:]))
    out[r] = dict(n=n, acc=P["acc"], first_acc=P["first_acc"], gain=P["acc"] - P["first_acc"], first_pos=P["first_box_pos_tok_median"],
                  checks=sum(P["recheck_before_counts"].values()) / nb, per1k=P["recheck_before_total_per1k"], changed=ch / nb,
                  confirm=nc / n, reopen=nr / n, mean_tok=P["mean_tok"], trunc=P["trunc"],
                  first_minus_REF_boot=B.get("bootstrap", {}).get(r, {}).get("first"), final_minus_REF_boot=B.get("bootstrap", {}).get(r, {}).get("final"))
    v = out[r]
    print(f"{r:30s} conf {v['confirm']:.1f} reopen {v['reopen']:.1f} pos {v['first_pos']/1000:.1f}k checks {v['checks']:.1f} "
          f"first {100*v['first_acc']:.1f} final {100*v['acc']:.1f} changed {100*v['changed']:.0f} tok {v['mean_tok']:.0f}", flush=True)
if CHECK:
    R = out["f_TdecayB0_s3_step20"]
    got = (round(R["confirm"], 1), round(R["reopen"], 1), round(R["checks"], 1), round(100 * R["first_acc"], 1))
    assert got == (5.4, 5.3, 44.3, 54.2), got
    print("check OK", got)
json.dump({"_doc": __doc__, "sets": SETS, "ref": REF, "rows": out}, open(f"{O}/{TAG}.json", "w"), indent=1)
print("wrote", f"{O}/{TAG}.json")
