#!/usr/bin/env python
r"""학습 풀 선별 — 자발 수정이 **일어나는 자리**만 남긴다. gold 는 선별에 쓰지 않는다.

`--select state`(기본) = 합의 상태로 ALL_SAME·NOANS 제외 · `all` = 전부. (learnability·keep_n 파일럿 표집·pass 구간 필터·탐침 선택 `--probe_out` 은 어떤 잡도 안 써서 10-21 삭제.) gold 정오는 저장만(보고용).
산출: parquet(`prompt` 는 PROMPT_VARIANT 로 굽는다) · `.texts.jsonl`(전 롤아웃) · `.prefixes.jsonl`
(**선별 안 된** 문제의 첫 박스 닫힘까지 앞부분 → mc/probe.py) · `.summary.json`.

`--pfx_from <pool>.texts.jsonl --commit_scores <box_scores.jsonl>`(SPONT_PFX, GPU 없음; 수정 22, `mc.shift_check --boxes` 산출)
= **선별된** 문제의 약속 무게 ≥ .5 인 첫 박스에서 자른 앞부분 + gold 라벨 · 유효 반반 `weight`(`pfx_commit_records`) — `--probe_selection`·
`--val` 과 문제가 겹치면 즉사. `--model_path` = 토큰 경계·길이용 토크나이저. `--pfx_screen <pfx.parquet>` = 학습 가능 앞부분 거르기(`pfx_screen`: 선택 json → `mc.probe` K 이어쓰기 → 0<p<1 만).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mc import context as ctx
from mc.credit import label_correct
from mc.grade import boxed_spans, grade_answer, grade_math, parse_options, revision_zone

#: state 선별이 남기는 상태 — ALL_SAME(수정률 2.05%)과 NOANS(예산 절단 인공물, 구간 불성립)를 뺀다.
KEEP_STATES = ("DOMINANT", "SPLIT", "SCATTER")


def select(rows_in, texts, k: int) -> tuple[list[int], dict]:
    """문제별 상태 + 남길 인덱스 + 상태별 base 자발 수정률(첫 박스 ≠ 마지막 박스 행 비율)."""
    keep, states, tab = [], [], {}
    for p, _src in enumerate(rows_in):
        cell = texts[p * k:(p + 1) * k]
        st = str(ctx.agreement_state([t["ans"] for t in cell], k=k)["state"])
        states.append(st)
        c = tab.setdefault(st, {"problems": 0, "rows": 0, "revised": 0, "correct": 0})
        c["problems"] += 1
        c["rows"] += len(cell)
        c["revised"] += sum(int(t["revised"]) for t in cell)
        c["correct"] += sum(int(t["correct"]) for t in cell)
        if st in KEEP_STATES:
            keep.append(p)
    for c in tab.values():
        c["revise_rate"] = c["revised"] / max(1, c["rows"])
        c["acc"] = c["correct"] / max(1, c["rows"])
    return keep, {"by_state": tab, "n_problems": len(rows_in), "n_kept": len(keep),
                  "n_excluded_noans": sum(1 for x in states if x == "NOANS"),
                  "n_excluded_all_same": sum(1 for x in states if x == "ALL_SAME"),
                  "kept_frac": len(keep) / max(1, len(rows_in)),
                  "keep_states": list(KEEP_STATES), "states": states}


def rollout_records(src: dict, p: int, texts: list[str], variant: str, tok=None) -> list[dict]:
    """한 문제의 K 롤아웃 → 행 기록. `event` = 답이 바뀜 ∧ 첫 답이 **LOO 형제 다수결**로 오답
    (학습의 LABEL=majority 와 같은 자) · gold 정오는 `first_correct_gold`/`correct` 로 저장만."""
    gold, finals = str(src["gold"]), [ctx.turn1_answer(t) for t in texts]
    uid = hashlib.md5(str(src["problem"]).encode()).hexdigest()[:12]
    out = []
    for j, t in enumerate(texts):
        z, sp = revision_zone(t), boxed_spans(t)
        first = sp[0][0] if sp else ""
        fm = label_correct(first, label="majority", sib_answers=finals, self_idx=j)
        rev = bool(z and z["revised"])
        out.append({"problem_idx": p, "uid": uid, "problem": str(src["problem"]), "gold": gold,
                    "prompt_variant": variant, "text": t, "first_answer": first,
                    "final_answer": finals[j], "ans": finals[j], "revised": rev,
                    "first_correct_gold": bool(first) and bool(grade_answer(first, gold)),
                    "first_correct_major": fm, "event": rev and fm == 0.0,
                    "correct": bool(grade_math(t, gold)), "prefix_end": first_box_cut(t, tok)})
    return out


def first_box_cut(text: str, tok=None) -> int | None:
    r"""첫 `\boxed{…}` 닫는 괄호 바로 뒤 위치(없으면 None) — 탐침·PFX 앞부분을 자르는 유일한 자리. `tok` 을 주면
    그 괄호를 담은 **토큰의 끝**으로 민다: 정책은 `}\n`·`}}\n`·`}$` 를 한 토큰으로 내므로(0923 검토 62%) 맨 `}` 에서
    끊으면 정책이 스스로는 서지 않는 경계에서 «다시 볼까» 를 배우게 된다."""
    sp = boxed_spans(text)
    return _tok_end(text, sp[0][2], tok) if sp else None


def _tok_end(text: str, e: int, tok=None) -> int:
    if tok is None:
        return e
    offs = tok(text, return_offsets_mapping=True, add_special_tokens=False)["offset_mapping"]
    return next((y for x, y in offs if x < e <= y), e)


def online_prefix(text: str, problem: str, gold: str, tok=None) -> dict | None:
    r"""PFX_ONLINE(a222) — 정책이 이번 스텝에 쓴 첫 시도를 **첫** `\boxed{…}` 를 담은 토큰 끝에서 자르고 gold 로 채점(없으면 None).
    저장 앞부분과 다르게 약속 무게·글자 거부 조건은 없다(학습된 정책에선 박스의 96% 가 그 거르기에 떨어짐, p893r2)."""
    sp = boxed_spans(text)
    if not sp:
        return None
    return {"prefix": text[:_tok_end(text, sp[0][2], tok)], "first_answer": sp[0][0], "box_k": 0, "label": str(gold), "gold": str(gold),
            "first_wrong": not grade_answer(sp[0][0], str(gold), parse_options(problem))}


def prefix_records(recs: list[dict], selected: set) -> list[dict]:
    """선별 **안 된** 문제의 롤아웃 → «첫 `\\boxed{…}` 닫는 괄호까지» 앞부분(탐침 입력)."""
    return [{"uid": r["uid"], "problem_idx": r["problem_idx"], "problem": r["problem"],
             "gold": r["gold"], "prefix": r["text"][:r["prefix_end"]],
             "first_correct": r["first_correct_gold"]}             # gold = 측정 전용
            for r in recs if r["problem_idx"] not in selected and r["prefix_end"] is not None]


def pfx_commit_records(texts: list[dict], box_rows: list[dict], thr: float = 0.5, veto: bool = True,
                       selected: bool = True) -> tuple[list[dict], dict]:
    r"""수정 22·23a PFX — 롤아웃(`selected` 쪽)을 약속 무게(`shift_check.box_rows` 의 commit_weight) ≥ thr ∧ ¬글자 중간 판정
    (`mc.probe.intermediate_box`, `veto`) 인 **첫** 박스의 토큰 끝에서 자른다(없으면 앞부분 없음). 라벨 = gold · 첫 답 정오 =
    선택지 대응 채점(`grade_answer`+`parse_options`) · 가지치기 없이 둘 다 남기고 `weight` = N/(2·부류 수)(유효 반반).
    box_rows 는 롤아웃 순서(박스 있는 것만)로 맞춘다. 요약에 거부 없는 판의 수도 싣는다."""
    from mc.probe import intermediate_box  # noqa: PLC0415
    boxes: dict[str, list[dict]] = {}
    for b in box_rows:
        if bool(b.get("selected")) == selected:
            boxes.setdefault(str(b["uid"]), []).append(b)
    recs, seen, none_, n_noveto = [], {}, 0, 0
    for r in (t for t in texts if bool(t["selected"]) == selected):
        j = seen[str(r["uid"])] = seen.get(str(r["uid"]), -1) + 1
        if not boxed_spans(r["text"]):
            continue
        b = boxes[str(r["uid"])].pop(0)
        if b["boxes"][0]["answer"] != boxed_spans(r["text"])[0][0]:
            raise SystemExit(f"[MC][PFX] 박스 점수 순서가 롤아웃과 어긋난다: {r['uid']}:{j}")
        sp = boxed_spans(r["text"])
        ok = [x for x in b["boxes"] if (x["commit_weight"] or 0) >= thr]
        n_noveto += bool(ok)
        k = next((x for x in ok if not (veto and intermediate_box(r["text"], sp[x["k"]][1], sp[x["k"]][2]))), None)
        if k is None:
            none_ += 1
            continue
        opt, gold = parse_options(r["problem"]), str(r["gold"])
        recs.append({"problem_uid": r["uid"], "problem_idx": int(r["problem_idx"]), "rollout": j, "problem": r["problem"],
                     "pfx_id": f"{r['uid']}:{j}:{k['k']}", "prefix": r["text"][:k["cut"]], "first_answer": k["answer"],
                     "label": gold, "gold": gold, "box_k": k["k"], "commit_weight": k["commit_weight"],
                     "first_wrong": not grade_answer(k["answer"], gold, opt), "choice": opt is not None})
    n_w = sum(r["first_wrong"] for r in recs)
    for r in recs:
        r["weight"] = len(recs) / (2 * (n_w if r["first_wrong"] else len(recs) - n_w))
    ws = [r["weight"] for r in recs]
    return recs, {"n_rollouts": sum(bool(t["selected"]) == selected for t in texts), "n_no_box": sum(
        bool(t["selected"]) == selected and not boxed_spans(t["text"]) for t in texts), "n_no_committed_box": none_,
        "veto": veto, "n_rows_without_veto": n_noveto, "n_rows": len(recs),
        "n_wrong": n_w, "n_right": len(recs) - n_w, "n_choice": sum(r["choice"] for r in recs),
        "box_k_hist": {k: sum(r["box_k"] == k for r in recs) for k in sorted({r["box_k"] for r in recs})},
        "weight": {"wrong": next((r["weight"] for r in recs if r["first_wrong"]), None),
                   "right": next((r["weight"] for r in recs if not r["first_wrong"]), None), "sum": sum(ws)},
        "thr": thr, "label": "gold"}


def build_pfx(a) -> int:
    """`--pfx_from` 본체 — 원 풀 parquet(`<base>.parquet`) 행에 extra_info(앞부분·라벨)를 얹어 쓴다."""
    import pandas as pd
    from transformers import AutoTokenizer

    from mc.trainer import check_prompt_lengths
    tok = AutoTokenizer.from_pretrained(a.model_path)
    texts = [json.loads(x) for x in open(a.pfx_from) if x.strip()]
    recs, summ = pfx_commit_records(texts, [json.loads(x) for x in open(a.commit_scores) if x.strip()], veto=not a.no_veto)
    probe = {str(r["uid"]) for r in json.loads(Path(a.probe_selection).read_text())}
    val = set(pd.read_parquet(a.val)["problem"].astype(str))
    for name, bad in (("탐침 선택", {r["problem_uid"] for r in recs} & probe),
                      ("val", {r["problem"] for r in recs} & val)):
        if bad:
            raise SystemExit(f"[MC][PFX] 학습 앞부분이 {name} 과 {len(bad)} 문제 겹친다 — 분리 위반.")
    pool = pd.read_parquet(a.pfx_from.removesuffix(".texts.jsonl") + ".parquet")
    src = {str(r["problem"]): r for r in pool.to_dict("records")}
    keys = ("pfx_id", "problem_uid", "problem_idx", "prefix", "first_answer", "label", "first_wrong", "gold", "weight", "box_k", "commit_weight")
    pd.DataFrame([{**src[r["problem"]], "extra_info": {**src[r["problem"]]["extra_info"],
                                                       **{k: r[k] for k in keys}}}
                  for r in recs]).to_parquet(a.out, index=False)
    summ.update(pfx_from=a.pfx_from, out=a.out, disjoint_from=[a.probe_selection, a.val], label="gold (commit-cut, 수정 22)",
                n_first_wrong_gold=sum(not grade_answer(r["first_answer"], src[r["problem"]]["gold"])
                                       for r in recs))                       # 감시 전용
    summ["prompt_tokens"] = check_prompt_lengths(tok, a.out, 0)          # 앞부분 포함 → MAX_PROMPT
    enc = lambda x: tok.encode(x, add_special_tokens=False)  # noqa: E731
    summ["n_prefix_token_split_mismatch"] = sum(       # 에이전트 루프(템플릿 ids + 앞부분 ids) ≡ 이어 붙인 문자열
        enc(ctx.turn1_prompt(tok, r["problem"], ctx.head_variant())) + enc(r["prefix"])
        != enc(ctx.turn1_prompt(tok, r["problem"], ctx.head_variant()) + r["prefix"]) for r in recs)
    Path(a.out).with_suffix(".summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2))
    print(f"[MC][PFX] {summ}", flush=True)
    return 0


def pfx_screen(a) -> int:
    r"""`--pfx_screen <pfx.parquet>` — 학습 가능 앞부분 거르기(0923: PFX 10스텝 그룹의 ~85% 가 r 상수라 기울기 0).
    `--screen_texts` 없으면 탐침 형식 선택 json 을 `--out` 에 쓴다(gold 칸 = **라벨** → `mc.probe` 가 K 이어쓰기를 라벨로
    채점, gold 미사용). 있으면 그 texts.jsonl 에서 앞부분별 p = 라벨 일치율을 세어 0<p<1 행만 `--out` parquet 에 남긴다."""
    import pandas as pd
    df = pd.read_parquet(a.pfx_screen)
    if not a.screen_texts:
        sel = [{"pid": i, "uid": e["problem_uid"], "problem": q, "prefix": e["prefix"], "gold": e["label"],
                "first_correct": not e["first_wrong"]} for i, (q, e) in enumerate(zip(df["problem"], df["extra_info"]))]
        Path(a.out).write_text(json.dumps(sel, ensure_ascii=False))
        return print(f"[MC][PFX] 거르기 선택 {len(sel)} → {a.out}") or 0
    by: dict[int, list[float]] = {}
    for x in open(a.screen_texts):
        r = json.loads(x)
        by.setdefault(int(r["pid"]), []).append(float(r["final_correct"]))
    keep = [i for i in range(len(df)) if 0 < sum(by.get(i, [0])) < len(by.get(i, [0]))]
    out = df.iloc[keep].reset_index(drop=True)
    out.to_parquet(a.out, index=False)
    fw = out["extra_info"].map(lambda e: bool(e["first_wrong"]))
    summ = {"from": a.pfx_screen, "screen_texts": a.screen_texts, "n_in": len(df), "n_screened": len(by),
            "n_keep": len(out), "n_keep_wrong": int(fw.sum()), "n_keep_right": int((~fw).sum())}
    Path(a.out).with_suffix(".summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2))
    return print(f"[MC][PFX] {summ}", flush=True) or 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", help="parquet:<path>[:<level>]")
    ap.add_argument("--model_path")
    for k in ("--pfx_from", "--probe_selection", "--val", "--pfx_screen", "--screen_texts", "--commit_scores"):  # SPONT_PFX
        ap.add_argument(k)
    ap.add_argument("--no_veto", action="store_true")         # --commit_scores: 글자 중간 거부 끄기(보고용)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--max_tokens", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--gpu_util", type=float, default=0.80)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--select", choices=("state", "all"), default="state",
                    help="state=합의 상태(기본) · all=전부(수정 29 새 앞부분: 같은 문제)")
    ap.add_argument("--out", required=True, help="선별된 parquet 경로")
    a = ap.parse_args(argv)
    if a.pfx_screen:
        return pfx_screen(a)
    if a.pfx_from:
        if not (a.probe_selection and a.val and a.model_path and a.commit_scores):   # LOO 다수결 판(pfx_records)은 a222 에 삭제
            raise SystemExit("[MC][PFX] --probe_selection·--val(분리 확인)·--model_path(토큰 경계)·--commit_scores 가 필요하다.")
        return build_pfx(a)
    if not (a.model_path and (a.dataset or "").startswith("parquet:")):
        raise SystemExit("[MC] --model_path 와 --dataset parquet:<path> 가 필요하다(원 컬럼을 그대로 싣는다).")

    import pandas as pd
    from vllm import SamplingParams

    from mc.grade import selftest
    from mc.rollout import build_engine
    selftest()
    parts = a.dataset.split(":", 2)
    df = pd.read_parquet(parts[1])
    if len(parts) > 2:
        df = df[[(e or {}).get("level") == parts[2] for e in df["extra_info"]]].reset_index(drop=True)
    if a.limit:
        df = df.head(a.limit)
    rows_in = df.to_dict("records")
    print(f"[MC][POOL] {parts[1]}: {len(rows_in)} 문제 × K={a.k}", flush=True)

    llm, tok = build_engine(a.model_path, max_tokens=a.max_tokens, gpu_util=a.gpu_util,
                            seed=a.seed)
    prompts = [ctx.turn1_prompt(tok, str(r["problem"])) for r in rows_in]
    # ★프롬프트 길이 기록 — MAX_PROMPT 를 이 값으로 정해야 verl 이 긴 문제를 조용히 안 버린다(0921).
    plens = sorted(len(tok.encode(x, add_special_tokens=False)) for x in prompts)
    prompt_stat = {"max": plens[-1], "p99": plens[min(len(plens) - 1, int(0.99 * len(plens)))],
                   "p50": plens[len(plens) // 2], "n": len(plens)}
    print(f"[MC][POOL] 프롬프트 토큰 {prompt_stat}", flush=True)
    outs = llm.generate(prompts, SamplingParams(n=a.k, temperature=1.0, top_p=1.0,
                                                max_tokens=a.max_tokens, seed=a.seed))
    variant = ctx.default_variant()
    texts = [r for p, (src, o) in enumerate(zip(rows_in, outs))
             for r in rollout_records(src, p, [c.text for c in o.outputs], variant, tok)]

    keep, summ = select(rows_in, texts, a.k)
    if a.select == "all":                                # 수정 29: 이미 고른 학습 풀을 다른 정책으로 다시 풂 — 문제 그대로
        keep = list(range(len(rows_in)))
        summ.update(select_mode="all", n_kept=len(keep), kept_frac=1.0)
    out_df = df.iloc[keep].copy()
    out_df["state"] = [summ["states"][p] for p in keep]      # 원 컬럼은 그대로 + state 하나
    out_df["_p"] = keep                                      # 최종 선별 추적용(쓰기 전에 뺀다)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    chosen = {int(x) for x in out_df.pop("_p")}
    out_df["prompt"] = [ctx.build_math_prompt(str(q), variant) for q in out_df["problem"]]
    out_df.to_parquet(a.out, index=False)
    base = str(Path(a.out).with_suffix(""))
    with open(base + ".texts.jsonl", "w") as fh:
        fh.writelines(json.dumps({**{k: v for k, v in r.items() if k not in ("ans", "prefix_end")},
                                  "selected": r["problem_idx"] in chosen}, ensure_ascii=False) + "\n"
                      for r in texts)
    pre = prefix_records(texts, chosen)
    with open(base + ".prefixes.jsonl", "w") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in pre)
    summ["prefixes"] = {"n": len(pre), "wrong_first": sum(not r["first_correct"] for r in pre),
                        "right_first": sum(bool(r["first_correct"]) for r in pre)}
    summ.update({"dataset": a.dataset, "model_path": a.model_path, "k": a.k, "out": a.out,
                 "select": a.select, "prompt_variant": variant,
                 "event": "revised ∧ first answer wrong by LOO sibling majority (gold unused)",
                 "prompt_tokens": prompt_stat})
    summ.pop("states")
    Path(a.out).with_suffix(".summary.json").write_text(
        json.dumps(summ, ensure_ascii=False, indent=2, default=float))
    for st, c in sorted(summ["by_state"].items()):
        print(f"  {st:9s} problems={c['problems']:5d} revise_rate={c['revise_rate']:.4f} "
              f"acc={c['acc']:.4f}")
    print(f"[MC][POOL] kept {summ['n_kept']}/{summ['n_problems']} "
          f"({summ['kept_frac']:.3f}) -> {a.out} · prefixes {summ['prefixes']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
