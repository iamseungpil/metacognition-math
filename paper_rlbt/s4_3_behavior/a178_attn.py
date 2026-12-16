# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a178_attn.py (2026-11-09); only path lines differ (tests/check_copies.py).
"""a178 (11-07, experiment E): after the first answer, how much attention goes back to the first attempt - before vs after RLBT, on the SAME text?
Texts = base-model test solutions (eval/rl_base_{aime24,aime25,hmmt25}/texts.jsonl). Selection uses only these texts (model-independent):
  eligible = has a first \\boxed, >= MINC tokens after it, context (prompt + first attempt + 512 query tokens) <= CAP; first answer graded vs gold (mc.grade).
  WRONG group = N problems (seeded sample) x 1 eligible solution with a wrong first answer; RIGHT group likewise (a problem may be in both groups).
Ids (a132 rendering): full = tok(turn1_prompt(problem,"plain") + text[:end of first \\boxed{..}]), cont = tok(text[end of first box:])[:512]; ids = full + cont, identical for both models.
Key spans: prompt = [0, len(tok(head))) | first = [len(tok(head)), len(full)) = the assistant response from its start up to and including the closing "}" of the first \\boxed |
  cont = [len(full), q] (the continuation up to and including the query itself). prompt + first + cont mass = 1 per query (checked).
Query for continuation token y_t (t < 512) = position len(full)+t-1, i.e. the position whose hidden state predicts y_t (a132's token classes are per predicted token).
Weights = softmax(q k^T / sqrt(d)) with post-RoPE q,k captured inside the sdpa call (only the selected query rows; GQA via repeat; causal mask), fp32, averaged over the 32 heads.
Model output itself is unchanged (sdpa runs as normal). Also reported: mass on key 0 (attention sink, part of prompt) and first-attempt mass renormalised without it. Statistic per problem = mean over its query tokens; CIs = bootstrap over problems (2,000, seed 0); paired diff RLBT - base.
usage: a178_attn.py [--validate] [--cap 16384] [--n 30] [--minc 32] [--dev cuda]   -> eval/a178_attn/{attn.json,tokens.npz} (--validate: checks only -> validate.json)"""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import argparse, json, os, random, sys

sys.path.insert(0, os.environ.get("RLBT_S42", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../s4_2_analysis")))
sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO))
import numpy as np  # noqa: E402
import a132_pmi_map as A  # noqa: E402
from mc.grade import boxed_spans, grade_answer  # noqa: E402

OUT = os.environ.get("RLBT_OUT_DIR", f"{A.E}/a178_attn")
RLBT = "f_TdecayB0_s3_step20"
NQ = 512
CLS = A.CLS                       # boundary, copy, confirm, reopen, other
CAP = {}                          # capture state: qpos (LongTensor), spans [(name, s0, s1)], mass {layer: [nspan, nq]}, rows (validation: {layer: [H, nq, T]})


def select(tok, cap, n, minc, seed=0):
    """Model-independent selection from the base texts. Returns rows (dicts) for WRONG then RIGHT and counts of what was excluded."""
    pool, cnt = {"wrong": {}, "right": {}}, dict(no_box=0, short_cont=0, over_cap=0, eligible=0)
    for a in A.answers("rl_base"):
        sp = boxed_spans(a["text"])
        if not sp:
            cnt["no_box"] += 1; continue
        a0 = sp[0][2]
        head = A.turn1_prompt(tok, a["problem"], "plain")
        hid = tok(head, add_special_tokens=False)["input_ids"]
        full = tok(head + a["text"][:a0], add_special_tokens=False)["input_ids"]
        assert full[:len(hid)] == hid, "prompt ids are not a prefix of the full ids"
        enc = tok(a["text"][a0:], add_special_tokens=False, return_offsets_mapping=True)
        cont = enc["input_ids"][:NQ]
        if len(cont) < minc:
            cnt["short_cont"] += 1; continue
        if len(full) + len(cont) > cap:
            cnt["over_cap"] += 1; continue
        cnt["eligible"] += 1
        g = "right" if grade_answer(sp[0][0], a["gold"]) else "wrong"
        wtext = a["text"][a0:]
        pool[g].setdefault(a["pid"], []).append(dict(pid=a["pid"], group=g, first_answer=sp[0][0], gold=a["gold"], nhead=len(hid), full=full, cont=cont,
                                                     cls=A.classes(a["text"][:sp[0][1]], wtext, enc["offset_mapping"][:len(cont)])))
    rng, rows = random.Random(seed), []
    for g in ("wrong", "right"):
        pids = sorted(pool[g]); cnt[f"{g}_problems_eligible"] = len(pids)
        for p in rng.sample(pids, min(n, len(pids))):
            rows.append(rng.choice(pool[g][p]))
    return rows, cnt


def install_capture():
    """Wrap the sdpa attention function: run it unchanged, and for CAP['qpos'] rows also compute the softmax weights (fp32) and their mass per span."""
    import torch
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen3 import modeling_qwen3
    for impl, orig in (("sdpa", ALL_ATTENTION_FUNCTIONS["sdpa"]), ("eager", modeling_qwen3.eager_attention_forward)):   # eager wrapped only for the validation cross-check
        ALL_ATTENTION_FUNCTIONS[impl] = make_wrapper(orig)


def make_wrapper(orig):
    import torch

    def wrapped(module, query, key, value, attention_mask, scaling=None, **kw):
        if CAP.get("qpos") is not None:
            qpos, T = CAP["qpos"], key.shape[2]
            assert int(qpos.max()) < T == query.shape[2], f"query position {int(qpos.max())} >= sequence length {T}"   # host-side check before any GPU gather
            q = query[0][:, qpos].float()                                              # [H, nq, D]
            k = key[0].float().repeat_interleave(module.num_key_value_groups, 0)       # [H, T, D] (GQA: head h uses kv head h // groups, = repeat_kv)
            causal = torch.arange(T, device=q.device)[None, :] > qpos[:, None]        # [nq, T] key after query -> masked
            mass, rows = [], []
            for h0 in range(0, q.shape[0], 8):
                w = torch.softmax((q[h0:h0 + 8] @ k[h0:h0 + 8].transpose(1, 2) * scaling).masked_fill(causal[None], float("-inf")), -1)   # [8, nq, T]
                mass.append(torch.stack([w[..., s0:s1].sum(-1) for _, s0, s1 in CAP["spans"]]))                                       # [nspan, 8, nq]
                if CAP.get("keep_rows"):
                    rows.append(w.cpu())
            CAP["mass"][module.layer_idx] = torch.cat(mass, 1).mean(1).cpu()          # head mean -> [nspan, nq]
            if CAP.get("keep_rows"):
                CAP["rows"][module.layer_idx] = torch.cat(rows, 0)                     # [H, nq, T]
        return orig(module, query, key, value, attention_mask, scaling=scaling, **kw)

    return wrapped


def run_row(model, r, dev, keep_rows=False, ids=None, qpos=None, spans=None):
    """One forward; returns {layer: [nspan, nq]} (and rows if keep_rows). Default spans/queries from the row."""
    import torch
    ids = ids if ids is not None else r["full"] + r["cont"]
    P = len(r["full"])
    qpos = qpos if qpos is not None else list(range(P - 1, P - 1 + len(r["cont"])))
    CAP.update(qpos=torch.tensor(qpos, device=dev), spans=spans or [("prompt", 0, r["nhead"]), ("first", r["nhead"], P), ("cont", P, None), ("sink", 0, 1)],
               mass={}, rows={}, keep_rows=keep_rows)
    with torch.no_grad():
        model.model(torch.tensor([ids], device=dev), use_cache=False)
    out = dict(CAP["mass"]), dict(CAP["rows"])
    CAP.update(qpos=None, mass={}, rows={})
    return out


def load(path, dev, impl="sdpa", fp32=False):
    import torch
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32 if fp32 else torch.bfloat16, attn_implementation=impl).to(dev).eval()


def copy_probes(r, n=12, k=20):
    """Continuation tokens y_t whose preceding n tokens + itself occur exactly once in all earlier ids, that once inside the first attempt
    -> up to k (t, source key position s of the copied token), evenly spread."""
    ids = r["full"] + r["cont"]; P = len(r["full"]); out = []
    for t in range(n, len(r["cont"])):
        g = r["cont"][t - n:t + 1]
        hits = [j for j in range(P + t - n) if ids[j:j + n + 1] == g]
        if len(hits) == 1 and hits[0] >= r["nhead"] and len(set(g)) > 4:
            out.append((t, hits[0] + n))
    return out[::max(1, len(out) // k)][:k]


def validate(rows, dev, cap):
    """Per row: rows sum to 1, span masses sum to 1; per copy probe: best (layer, head) weight on the source token (or its predecessor, same-token heads)
    vs the same statistic on random first-attempt keys, and how many (layer, head) put their argmax on the source. Pass = median ratio > 5 and
    >= half the probes have the source as argmax in >= 1 (layer, head), in each of the 2 rows; plus the fp32 eager cross-check."""
    import torch
    res = {"cap": cap, "checks": []}
    cand = [(r, cp) for r in rows if len(cp := copy_probes(r)) >= 5][:2]
    assert len(cand) == 2, "no 2 rows with >= 5 copy probes"
    model = load(A.BASE, dev)
    for r, probes in cand:
        P = len(r["full"]); m, rw = run_row(model, r, dev, keep_rows=True)
        tot = torch.stack([v[:3].sum(0) for v in m.values()])                                       # [L, nq] prompt+first+cont
        rowsum = max(float((w.sum(-1) - 1).abs().max()) for w in rw.values())
        pr = []
        for t, s in probes:
            W = torch.stack([w[:, t] for w in rw.values()])                                      # [L, H, T] rows of the query predicting y_t
            rnd = [j for j in random.Random(t).sample(range(r["nhead"] + 1, P), min(200, P - r["nhead"] - 1)) if abs(j - s) > 3]
            near = float(W[..., s - 1:s + 1].amax(-1).max()); far = float(W[..., rnd].amax(0).amax(0).mean())
            pr.append(dict(t=t, s=s, near=near, far=far, ratio=near / max(far, 1e-9), n_argmax=int((W.argmax(-1) == s).sum()), headmean_max=float(W[..., s].mean(1).max())))
        res["checks"].append(dict(pid=r["pid"], group=r["group"], ctx=P + len(r["cont"]), rowsum_maxdev=rowsum, spansum_maxdev=float((tot - 1).abs().max()), n_probes=len(pr),
                                  median_ratio=float(np.median([p["ratio"] for p in pr])), frac_probes_src_argmax=float(np.mean([p["n_argmax"] > 0 for p in pr])),
                                  median_best_head_on_src=float(np.median([p["near"] for p in pr])), first_mass_layer_mean=float(torch.stack([v[1] for v in m.values()]).mean()), probes=pr))
    r = cand[0][0]
    # eager cross-check on a truncated <= 1,000-token input (same rows' ids[:T]), all queries in the last 64 positions, layer 0/mid/last
    ids = (r["full"] + r["cont"])[:1000]; T = len(ids); qpos = list(range(T - 64, T))   # 11-07 fix: T = actual length (cap 16384 picks a 991-token row -> qpos 991..999 out of range = cudaErrorAssert)
    del model
    eager = load(A.BASE, dev, "eager", fp32=True)
    CAP.update(qpos=torch.tensor(qpos, device=dev), spans=[("all", 0, None)], mass={}, rows={}, keep_rows=True)
    with torch.no_grad():
        att = eager.model(torch.tensor([ids], device=dev), use_cache=False, output_attentions=True).attentions
    rw = dict(CAP["rows"]); CAP.update(qpos=None, mass={}, rows={})
    L = len(att); diffs = {l: float((att[l][0][:, qpos].float().cpu() - rw[l]).abs().max()) for l in (0, L // 2, L - 1)}
    res["eager_fp32_same_forward_maxabs_diff"] = diffs
    del eager
    ok = all(c["rowsum_maxdev"] < 1e-3 and c["spansum_maxdev"] < 1e-3 and c["median_ratio"] > 5 and c["frac_probes_src_argmax"] >= .5 for c in res["checks"]) and max(diffs.values()) < 1e-4
    res["pass"] = bool(ok)
    return res


def boot(x, B=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return dict(mean=None, lo=None, hi=None, n=0)
    rng = np.random.default_rng(seed); bs = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return dict(mean=float(x.mean()), lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)), n=int(len(x)))


def summarize(rows, M):
    """M[model][i] = array [L, 3, nq] (span masses). Problem-level means, by group / class, per layer + layer mean, paired diffs."""
    out = {}
    for g in ("wrong", "right", "all"):
        ix = [i for i, r in enumerate(rows) if g == "all" or r["group"] == g]
        d = {}
        for name in ("base", "rlbt", "diff"):
            per = np.stack([(M["rlbt"][i] - M["base"][i] if name == "diff" else M[name][i])[:, 1].mean(-1) for i in ix])     # [nprob, L] first-span mass
            d[name] = dict(layer_mean=boot(per.mean(1)), per_layer=[boot(per[:, l])["mean"] for l in range(per.shape[1])],
                           per_layer_ci=[(lambda b: [b["lo"], b["hi"]])(boot(per[:, l])) for l in range(per.shape[1])])
            d[name]["prompt_mass_layer_mean"] = boot(np.stack([(M["rlbt"][i] - M["base"][i] if name == "diff" else M[name][i])[:, 0].mean() for i in ix]))
            fx = lambda x: x[:, 1] / (1 - x[:, 3]).clip(1e-6)                                    # first-attempt mass renormalised without key 0 (attention sink)
            d[name]["first_mass_excl_sink_layer_mean"] = boot(np.stack([(fx(M["rlbt"][i]) - fx(M["base"][i]) if name == "diff" else fx(M[name][i])).mean() for i in ix]))
            d[name]["sink_mass_layer_mean"] = boot(np.stack([(M["rlbt"][i] - M["base"][i] if name == "diff" else M[name][i])[:, 3].mean() for i in ix]))
            d[name]["cont_mass_layer_mean"] = boot(np.stack([(M["rlbt"][i] - M["base"][i] if name == "diff" else M[name][i])[:, 2].mean() for i in ix]))
            bc = {}
            for k, c in enumerate(CLS):
                vals = [(M["rlbt"][i] - M["base"][i] if name == "diff" else M[name][i])[:, 1][:, np.array(rows[i]["cls"]) == k].mean() for i in ix if (np.array(rows[i]["cls"]) == k).any()]
                bc[c] = {**boot(vals), "n_tokens": int(sum((np.array(rows[i]["cls"]) == k).sum() for i in ix))}
            d[name]["by_class_layer_mean"] = bc
        d["n_problems"], d["n_query_tokens"] = len(ix), int(sum(len(rows[i]["cont"]) for i in ix))
        out[g] = d
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--validate", action="store_true"); ap.add_argument("--cap", type=int, default=16384)
    ap.add_argument("--n", type=int, default=30); ap.add_argument("--minc", type=int, default=32); ap.add_argument("--dev", default="cuda"); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    import torch
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(A.BASE)
    rows, cnt = select(tok, a.cap, a.n, a.minc)
    print(f"[a178] selected {len(rows)} rows (wrong {sum(r['group'] == 'wrong' for r in rows)}, right {sum(r['group'] == 'right' for r in rows)}) | {cnt}", flush=True)
    install_capture(); os.makedirs(OUT, exist_ok=True)
    if a.validate:
        if a.dev == "cpu":
            torch.set_num_threads(32)
        v = validate(sorted(rows, key=lambda r: len(r["full"]) + len(r["cont"])), a.dev, a.cap)
        json.dump(v, open(f"{OUT}/validate_cap{a.cap}_{a.dev}.json", "w"), indent=1)
        print("[a178] validate", json.dumps(v), flush=True)
        sys.exit(0 if v["pass"] else 3)
    if a.dev == "cpu":
        torch.set_num_threads(32)
    M = {}
    for name, path in (("base", A.BASE), ("rlbt", A.model_path(RLBT))):
        model = load(path, a.dev); M[name] = []  # per row [L, 4 spans (prompt, first, cont, sink=key 0), nq]
        for i, r in enumerate(rows):
            m, _ = run_row(model, r, a.dev)
            M[name].append(torch.stack([m[l] for l in sorted(m)]).numpy())                       # [L, 3, nq]
            if i % 10 == 0:
                print(f"[a178] {name} {i}/{len(rows)} {r['pid']} ctx={len(r['full']) + len(r['cont'])} first_mass={M[name][-1][:, 1].mean():.4f}", flush=True)
        del model; torch.cuda.empty_cache()
    res = dict(spec=__doc__, rlbt_model=A.model_path(RLBT), base_model=A.BASE, cap=a.cap, n_per_group=a.n, min_cont_tokens=a.minc, query_tokens=NQ, selection=cnt,
               rows=[dict(pid=r["pid"], group=r["group"], first_answer=r["first_answer"], gold=r["gold"], n_prompt=r["nhead"], n_first=len(r["full"]) - r["nhead"], n_query=len(r["cont"])) for r in rows],
               summary=summarize(rows, M))
    json.dump(res, open(f"{OUT}/attn{a.tag}.json", "w"), indent=1)
    np.savez_compressed(f"{OUT}/tokens{a.tag}.npz", pid=np.array([r["pid"] for r in rows for _ in r["cont"]]), group=np.array([r["group"] for r in rows for _ in r["cont"]]),
                        cls=np.concatenate([np.array(r["cls"], np.int8) for r in rows]), t=np.concatenate([np.arange(len(r["cont"])) for r in rows]).astype(np.int16),
                        base=np.concatenate([m.transpose(2, 0, 1) for m in M["base"]]).astype(np.float32), rlbt=np.concatenate([m.transpose(2, 0, 1) for m in M["rlbt"]]).astype(np.float32))   # [tokens, L, 4] (prompt, first, cont, sink)
    s = res["summary"]
    for g in ("wrong", "right"):
        print(f"[a178] {g}: first-attempt mass base {s[g]['base']['layer_mean']} rlbt {s[g]['rlbt']['layer_mean']} diff {s[g]['diff']['layer_mean']}", flush=True)
