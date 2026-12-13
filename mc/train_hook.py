#!/usr/bin/env python
r"""보상 자리 — mc 의 **유일한** 보상 계산(mc/credit.py 가 순수 함수를 준다). 남은 팔은 `SPONT_PFX` 하나뿐이다:
고정 첫 박스 앞부분 뒤 K 이어 쓰기 · r = 이어 쓰기의 최종 답 ≡ LOO 라벨(또는 gold) · verl GRPO. 라벨
`LABEL=gold|majority`."""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mc.grade import boxed_answer, boxed_spans, grade_answer
from mc.shift_check import _enc

# ── 팔 명세 ──────────────────────────────────────────────────────────────────
MC_ARM_SPECS: dict[str, dict] = {
    "SPONT_PFX": {"term": "pfx", "pfx": True,
                  "note": "고정 첫 박스 앞부분(프롬프트) 뒤 K 이어 쓰기 · r=최종 답≡LOO 라벨 · verl GRPO."},
}


def _f(env: str, default: float) -> float:
    v = os.environ.get(env)
    return default if v is None or not str(v).strip() else float(v)


def teacher_lam(step: int, d: float) -> float:
    """Teacher weight λ = max(0, 1 − (step−1)/d), d = PFX_OPSD_DECAY (same as RLRT `_compute_rlsd_lambda`); no decay → 1."""
    return max(0.0, 1.0 - (step - 1) / d) if d > 0 else 1.0


def knobs() -> dict:
    """The edge: every trainer env knob of `pfx_rewards`, read and checked once per step (the functions below take these values)."""
    k = {"trunc": (os.environ.get("PFX_TRUNC") or "keep").strip().lower(), "trunc_r": _f("PFX_TRUNC_R", 0.0), "rep": _f("PFX_REP", 0.0),
         "beta": _f("PFX_DISTILL", 0.0), "K": int(_f("PFX_OPSD_K", 0)), "tc": tctx_mode(),
         "dec": _f("PFX_OPSD_DECAY", 0.0), "bw": _f("PFX_BREAK_W", 1.0), "note": os.environ.get("PFX_BLIND_NOTE", ""),
         "mix": os.environ.get("PFX_MIX") or "", "cap": int(_f("PFX_CAP", 0)),
         "rlsd": os.environ.get("PFX_RLSD") or "", "eps": _f("PFX_RLSD_EPS", -1.0), "gate": os.environ.get("PFX_OPSD_GATE") or ""}
    if k["trunc"] not in ("keep", "mask", "zero", "newbox"):
        raise ValueError(f"[MC] PFX_TRUNC={k['trunc']!r} — keep|mask|zero|newbox (loop 42 는 실패로 삭제; zero = 10-22 표준 verl·RLRT GRPO 대조)")
    K, beta, tc = k["K"], k["beta"], k["tc"]
    if K < 0 or (K and beta <= 0) or (beta > 0 and not K) or (tc and K <= 0):
        raise ValueError("[MC] PFX_OPSD_K(수정 93) ≥ 0 · PFX_DISTILL>0 과 함께(가산 증류 단독은 11-19 삭제) — PFX_TEACHER_CTX(수정 98)는 PFX_OPSD_K>0·PFX_DISTILL>0 필요")
    if k["dec"] < 0 or (k["dec"] and not K):
        raise ValueError("[MC] PFX_OPSD_DECAY(11-16) ≥ 0 · PFX_OPSD_K>0 필요")
    if k["mix"] not in ("", "1") or (k["mix"] and k["dec"] <= 0) or k["cap"] < 0:
        raise ValueError("[MC] PFX_MIX=1 needs PFX_OPSD_DECAY>0 (the row mix follows λ) · PFX_CAP ≥ 0")
    if k["rlsd"] not in ("", "1", "kl") or (k["rlsd"] and (not tc or k["mix"] or (k["rlsd"] == "1" and _f("PFX_OPSD_COEF", 1.0) != 1.0))) or (k["eps"] != -1.0 and not (k["rlsd"] and 0 < k["eps"] < 1)):
        raise ValueError("[MC] PFX_RLSD=1|kl needs PFX_TEACHER_CTX; not with PFX_MIX; =1 not with PFX_OPSD_COEF≠1 (no KL term; kl: COEF scales the KL only) · PFX_RLSD_EPS in (0, 1), only with PFX_RLSD")
    if k["gate"] not in ("", "outcome") or (k["gate"] and (not K or not tc or k["rlsd"] or k["mix"])):
        raise ValueError("[MC] PFX_OPSD_GATE=outcome needs PFX_OPSD_K>0 and PFX_TEACHER_CTX; not with PFX_RLSD or PFX_MIX")
    return k


def mix_keep(first_wrong: list, lam: float, seed: int, step: int) -> set:
    """PFX_MIX=1 (a227, 12-06 port): prompt indices that keep their prefix; the others become plain full-solution prompts (prefix ""). n = round(λ·N), same share in each first_wrong class (wrong share = round(n·N_wrong/N)), RNG seeded by (data seed, step)."""
    N, rng, w = len(first_wrong), random.Random(1_000_003 * seed + step), [bool(x) for x in first_wrong]
    n = int(lam * N + 0.5); kw = int(n * sum(w) / max(1, N) + 0.5)   # noqa: E702
    return set(rng.sample([i for i in range(N) if w[i]], kw)) | set(rng.sample([i for i in range(N) if not w[i]], n - kw))


def outcome_rewards(r: list, cut: list, trunc: str, trunc_r: float, own_box=()) -> tuple[list, list]:
    """Outcome reward per row after truncation (pure): zero → cut rows get trunc_r and stay in GRPO (10-22/10-24) · mask → cut rows are dropped (수정 32/32c, DAPO overlong filtering: own uid, adv 0, loss mask 0) · newbox (12-10) → as zero, but a cut row whose continuation wrote its own box (own_box[i] = score "reopen") keeps its graded r · keep → graded at the last box. Returns (r, dropped rows)."""
    return ([trunc_r if i in cut and not (trunc == "newbox" and own_box[i]) else x for i, x in enumerate(r)] if trunc in ("zero", "newbox") else list(r)), (cut if trunc == "mask" else [])


def break_rows(rows: list, r: list, n_tok: list, cut: list) -> list:
    """Rows whose right first answer was broken (수정 43, the PFX_BREAK_W penalty) — rows in `cut` excluded (11-10: length is not a broken answer; PFX_BREAK_CUT, which counted them again, closed 12-06)."""
    return [i for i in range(len(rows)) if rows[i]["cls"] == "right" and r[i] <= 0 and n_tok[i] > 0 and i not in cut]


def derange(uids: list, seed: int, step: int) -> dict:
    """PFX_TEACHER_CTX=other (12-04 placebo): problem uid → another uid of the same batch (seeded shuffle, then shift by one = no fixed point when ≥ 2 uids)."""
    u = list(dict.fromkeys(uids)); random.Random(1_000_003 * seed + step).shuffle(u)   # noqa: E702
    return {a: u[(j + 1) % len(u)] for j, a in enumerate(u)}


def arm_spec(arm: str) -> dict:
    a = str(arm or "").upper()
    if a not in MC_ARM_SPECS:
        raise ValueError(f"[MC] arm={arm!r} 이 {sorted(MC_ARM_SPECS)} 에 없다.")
    return MC_ARM_SPECS[a]


def label_mode() -> str:
    m = (os.environ.get("LABEL") or "gold").strip().lower()
    if m not in ("gold", "majority"):
        raise ValueError(f"[MC] LABEL={m!r} 은 gold|majority 중 하나여야 한다.")
    return m


#: 지운 손잡이(+ `PMI2_*`) — 설정돼 있으면 `outcome_mode` 가 즉사시킨다(옛 큐 명령이 조용히 다른 팔로 도는 것을 막는다).
DELETED_KNOBS = ("W_PMI2", "PFX_CHECK_COST", "PFX_CHECK_W", "PFX_RIGHT_SHARE", "PFX_STOP", "PFX_STOP_W", "PFX_TAIL0", "PFX_REP_HARD", "PFX_DISTILL_ROWS",
                 "PFX_ALLOC", "PFX_ALLOC_SHUF", "PFX_CONFIRM", "PFX_BRAKE", "PFX_KEEP", "PFX_CELL_KEEP", "PFX_CELL_BREAK", "PFX_ONPOL", "PFX_FIN", "PFX_OUTCOME",
                 "PFX_VERDICT_SRC", "PFX_PROBE_TAU", "PFX_DISTILL_SIGN", "PFX_VERDICT", "PFX_VERDICT_MIN", "PFX_ROUTE", "MC_DUMP_ADV",
                 "PFX_DISTILL_START", "PFX_DISTILL_NOTE", "PFX_DISTILL_CLEAN", "PFX_ADV_CAP", "PFX_TEACH_POOL", "PFX_TEACH_BRIDGE", "PFX_TEACHER", "PFX_FORK", "PFX_DISTILL_SHUF",
                 "PFX_OPSD_SHUF", "PFX_ONLINE",   # 12-04 removed: unused since 10-29 / 11-22 / 11-25 (closed arms)
                 "PFX_OPSD_ROWS", "PFX_OPSD_NOCUT", "PFX_RIGHT_CAP", "PFX_BREAK_CUT", "PFX_OPSD_DIR")   # 12-06 removed: closed arms (docs/TRIED_AXES_1205.md); MC_TEACHER_PATH back 12-08


def outcome_mode() -> str:
    """`OUTCOME_MODE`(기본 group) — SPONT_PFX 는 group 전용(pfx_rewards 가 즉사시킨다)."""
    m = (os.environ.get("OUTCOME_MODE") or "group").strip().lower()
    if m != "group":
        raise ValueError(f"[MC] OUTCOME_MODE={m!r} — SPONT_PFX 는 group 전용")
    stale = sorted(k for k, v in os.environ.items() if v.strip() and (k in DELETED_KNOBS or k.startswith("PMI2_")))   # set = non-empty
    if stale:
        raise ValueError(f"[MC] 지운 손잡이 {stale} — PMI2·R2 검산 비용·STOP·TAIL0·REP_HARD·DISTILL_ROWS·ALLOC·CONFIRM·BRAKE·KEEP·FIN·OUTCOME·VERDICT·ROUTE"
                         "·MC_DUMP_ADV·DISTILL_START/NOTE/CLEAN·ADV_CAP·TEACH_POOL/BRIDGE·TEACHER=policy·FORK·DISTILL_SHUF·OPSD_SHUF·ONLINE·OPSD_ROWS·OPSD_NOCUT·RIGHT_CAP·BREAK_CUT·OPSD_DIR(사유: 사전등록 수정 33–97·docs/RESULTS_cd9.md) — 실패로 삭제됨")
    return m


def describe() -> str:
    from mc.context import default_variant  # noqa: PLC0415
    return f"label={label_mode()} outcome_mode={outcome_mode()} prompt_variant={default_variant()}"


# ── 중단 규칙 — PFX 는 파괴 가드 하나뿐이다 ─────────────────────────────────────
PFX_BREAK_LIMIT, PFX_BREAK_SPAN = 0.05, 3   #: PFX 유일한 가드(`pfx_guard`) — 하한 .05 · 기준선·최근 창 3스텝
FORK_OOM_MAX = 0.1   #: 눈 가린 나 채점 OOM 몫이 이를 넘으면 중단(선생님이 조용히 꺼지는 것을 막음)

HISTORY: list[dict] = []


def first_ref_path(name: str = "FIRST_REF.txt") -> Path | None:
    return (Path(d) / name) if (d := os.environ.get("MC_CKPT_DIR")) else None


def pfx_guard(steps) -> str | None:
    """PFX 파괴 가드 — break|right 최근 3스텝 평균 > max(.05, 2 × 처음 3스텝 평균)(라벨·gold 각각). 학습 풀은 답이 잘 바뀌는 문제라 base 부터 gold 파괴가 높다(스모크 step1 .125 대 탐침 .004) → 절대선 대신 자기 기준선의 2배. 기준선은 `FIRST_REF_PFX.json` 에 남겨 끊어 학습(resume)을 견딘다. 수정 36: `*_live`(PFX_TRUNC=mask 에서 학습에 들어가는 잘리지 않은 행만)가 있으면 그것으로 본다 — 잘린 행의 도중 박스 «망침» 은 길이 문제라 가드를 헛울렸다(0929 H4c), 기준선은 옛 키를 잇는다."""
    p = first_ref_path("FIRST_REF_PFX.json")
    ref = json.loads(p.read_text()) if p is not None and p.is_file() else {}
    live = "_live" if any("pfx_break_right_live" in s for s in steps) else ""
    for key in (f"pfx_break_right{live}", f"gold_pfx_break_right{live}"):   # 라벨 판은 보상이 스스로 낮춘다 → gold 로도 본다
        if key not in ref and live and key[:-5] in ref:
            ref[key] = ref[key[:-5]]
        xs, fresh = [v for v in (float(s.get(key, "nan")) for s in steps) if v == v], key not in ref
        if key not in ref and len(xs) >= PFX_BREAK_SPAN:
            ref[key] = sum(xs[:PFX_BREAK_SPAN]) / PFX_BREAK_SPAN
            if p is not None:
                p.write_text(json.dumps(ref))
        m = sum(xs[-PFX_BREAK_SPAN:]) / PFX_BREAK_SPAN if len(xs) >= PFX_BREAK_SPAN + fresh else 0.0   # 수정 85b: 새 학습은 스텝 1(학습 전 정책) 을 창에서 뺀다 · resume 은 그대로
        lim = _f("PFX_GUARD_ABS", 0.0) or max(PFX_BREAK_LIMIT, 2 * ref.get(key, PFX_BREAK_LIMIT))   # 수정 53: 씨앗 무관 절대 한계
        if key in ref and m > lim:
            return (f"PFX 파괴 가드 — {key} 최근 {PFX_BREAK_SPAN}스텝 평균 {m:.4f} > {lim:.4f}"
                    f"({'절대 한계 PFX_GUARD_ABS' if _f('PFX_GUARD_ABS', 0.0) else 'max(.05, 2 × 기준선)'}, 기준선 {ref[key]:.4f})"
                    ": 맞은 첫 답을 깨고 있다.")
    last = steps[-1] if steps else {}
    if "ds_oom" in last and last["ds_oom"] > FORK_OOM_MAX * max(1.0, last["ds_rows"] + last["ds_oom"]):   # 리뷰 10-12·10-17: 선생님 채점이 조용히 꺼지지 않게
        return f"눈 가린 나 채점 OOM {last['ds_oom']:.0f}/{last['ds_rows'] + last['ds_oom']:.0f} > {FORK_OOM_MAX:.0%} — 선생님이 조용히 꺼진다."
    return None


def write_aborted(reason: str) -> None:
    if d := os.environ.get("MC_CKPT_DIR"):
        try:
            Path(d).mkdir(parents=True, exist_ok=True)
            (Path(d) / "ABORTED.txt").write_text(reason + "\n")
        except Exception as e:
            print(f"[MC] ABORTED.txt 기록 실패: {type(e).__name__}: {e}", flush=True)


# ── 토큰 자리 ────────────────────────────────────────────────────────────────
def char_to_tok(tok, ids, c: int) -> int:
    """문자 오프셋 c → 그 앞의 토큰 개수(이분 탐색). ★skip_special_tokens 는 `decode_active` 와 같다."""
    lo, hi = 0, len(ids)
    while lo < hi:
        mid = (lo + hi) // 2
        if len(tok.decode(ids[:mid], skip_special_tokens=True)) < c:
            lo = mid + 1
        else:
            hi = mid
    return lo


# ── 보상 훅 본체 ─────────────────────────────────────────────────────────────
def token_rewards(data, tok, trainer, step) -> tuple[list, dict, dict]:
    """(토큰 보상 [B, T], 구간 크레딧 {행: (시작토큰, [토큰별])}, 계기) — 유일한 팔 SPONT_PFX 로 곧장 위임."""
    arm = str(getattr(getattr(trainer.config, "algorithm", None), "math_arm", "") or "").upper()
    return pfx_rewards(data, tok, trainer, step, arm_spec(arm))


def pfx_rewards(data, tok, trainer, step, spec) -> tuple[list, dict, dict]:
    r"""SPONT_PFX — 응답 = 고정 앞부분(프롬프트, `mc.trainer.prefix_agent_loop`) 뒤 이어 쓰기. r = 1[앞부분+이어 쓰기의 최종 답 ≡ L](`mc.probe.score` — 새 박스가 없으면 앞부분의 첫 답; L = gold 또는 parquet 다수결 `label`)을 마지막 토큰에 → verl GRPO(같은 앞부분 K 개 = 같은 uid). 앞부분 무게는 **표집**에서만(`trainer.pfx_sampler`, 수정 25). PFX_TRUNC: keep(도중 박스로 채점) · mask(32/32c, 학습에서 제외 — 묶음 통계·손실 분모·KL 밖) · zero(잘린 행 보상 0, 학습에 남김 — 10-22 GRPO 기준선 대조 전용; 28f 의 앞부분 판 실패와 별개). 곱(결과 adv 재배분): PFX_BREAK_W=w(43, 맞은 첫 답 뒤집은 실패 × w). 가산: PFX_REP=c(43, `pfx_rep`, 같은 답 LOOP_RUN 번째 뒤 −c). 선생님: PFX_DISTILL>0 + PFX_OPSD_K=k(`pfx_opsd`), 문맥 = `teacher_heads`. PFX_RLSD=1 = 선생님이 KL 대신 결과 adv 말별 가중(`pfx_rlsd`), =kl = KL 과 가중 둘 다 · PFX_GUARD_ABS = 파괴 가드 절대 한계."""
    from mc.probe import per_problem, score  # noqa: PLC0415
    from mc.trainer import col, decode_active  # noqa: PLC0415
    if outcome_mode() != "group":
        raise ValueError("[MC] SPONT_PFX 는 OUTCOME_MODE=group 전용이다.")
    kn, nt, lbl = knobs(), data.non_tensor_batch, label_mode()
    B, T = data.batch["responses"].shape
    if kn["cap"] >= T:
        raise ValueError(f"[MC] PFX_CAP={kn['cap']} ≥ response width {T} — no effect (set RL_PFX/RESP_LEN above it)")
    plen = data.batch["prompts"].shape[-1]
    n_tok = [int(data.batch["attention_mask"][i, plen:].sum()) for i in range(B)]
    texts = decode_active(tok, data)
    pre, lab, pu, gold = (col(nt, k) for k in ("prefix", "label", "problem_uid", "gold"))
    L = [str(g) if lbl == "gold" else str(x) for g, x in zip(gold, lab)]
    sc = getattr(__import__((m := os.environ["MC_SCORER"].split(":"))[0], fromlist=[m[1]]), m[1]) if os.environ.get("MC_SCORER") else None   # 12-10 code track: MC_SCORER=module:obj (score/first_ok[/batch]) replaces mc.probe.score + the box class
    score = sc.score if sc else score; getattr(sc, "batch", None) and sc.batch(pre, texts, L)   # noqa: E702 — batch = grade all rows at once (score() then reads its cache)
    a0 = [boxed_answer(p) or "" for p in pre]   # 약속한 첫 답 = 앞부분의 **마지막** 박스(수정 22/23: 앞에 중간 박스 가능, 0925 수리)
    rows: dict[str, list[dict]] = {"": [], "gold_": []}
    for i in range(B):
        for key, ref in (("", L[i]), ("gold_", str(gold[i]))):          # gold_ = 감시 전용
            cls = "none" if not pre[i] else "right" if (sc.first_ok(pre[i], ref) if sc else grade_answer(a0[i], ref)) else "wrong"   # none = 빈 앞부분(GRPO 행, 28h)
            rows[key].append({"uid": str(pu[i]), "cls": cls,
                              "n_tok": n_tok[i], "trunc": n_tok[i] >= (kn["cap"] if pre[i] and kn["cap"] else T), **score(pre[i], texts[i], ref)})
    trunc, cut = kn["trunc"], [i for i in range(B) if rows[""][i]["trunc"]]   # 상한에서 잘림 = 응답을 끝내지 못함
    r, drop = outcome_rewards([float(x["final_correct"]) for x in rows[""]], cut, trunc, kn["trunc_r"], [x["reopen"] for x in rows[""]])
    if drop:                # 수정 32/32c(DAPO overlong filtering): 잘린 행 = 고유 uid(GRPO 묶음 통계 밖) · adv 0 · 손실 마스크 0
        nt["uid"] = np.array([f"{u}#cut{i}" if i in drop else str(u) for i, u in enumerate(nt["uid"])], dtype=object)
    tlr = [[r[i] if t == n_tok[i] - 1 else 0.0 for t in range(int(T))] for i in range(B)]   # 마지막 말에만 결과
    groups = {u: {r[i] for i in ix} for u, ix in _groups(nt).items() if ix[0] not in drop}
    nw = float(sum(x["cls"] == "wrong" for x in rows[""]))
    tel = {"pfx_wrong_rows": nw, "pfx_right_rows": float(sum(x["cls"] == "right" for x in rows[""])), "pfx_r": sum(r) / max(1, B),
           "pfx_cut_rows": float(len(cut)), "pfx_cut_correct": float(sum(rows[""][i]["final_correct"] for i in cut)),
           "gold_pfx_acc": sum(x["final_correct"] for x in rows["gold_"]) / max(1, B),
           "informative_groups": sum(len(v) > 1 for v in groups.values()) / max(1, len(groups)),
           "pfx_informative_n": float(sum(len(v) > 1 for v in groups.values())), "pfx_groups": float(len(groups)),
           "pfx_fix_rows": float(sum(x["cls"] == "wrong" and x["final_correct"] for x in rows[""])),
           "r_last_all": r, "v5_mode": "pfx", "outcome_mode": "group"}
    for key, rs in rows.items():
        for name, per in per_problem(rs).items():
            if not (key and name in ("tokens", "trunc")):
                tel[f"{key}pfx_{name}"] = (sum(per.values()) / len(per)) if per else float("nan")
    credit: dict = {}
    if (c := kn["rep"]) > 0:        # 수정 43 쓸데없는 반복 확인에만 작은 벌(가산)
        tel.update(pfx_rep(loop_points(tok, data, texts, n_tok), n_tok, c, credit, drop))
    beta, K, tc = kn["beta"], kn["K"], kn["tc"]
    sd, heads, rb = teacher_heads(tok, data, nt, rows[""], n_tok, pre, gold, trainer, step, tc, kn["note"]) if tc else (ds_rows(rows[""], n_tok, drop, ("wrong",)) if beta > 0 else [], None, {})   # 원판: 학생 틀린 첫 답 행(수정 97)
    lam = teacher_lam(step, kn["dec"])   # 11-16 선형 감쇠 — 0 이면 선생님 전방 계산도 생략
    lam = float(lam > 0) if kn["mix"] else lam   # PFX_MIX: kept rows get weight 1, the row mix (`mix_keep`) carries the decay
    bl, tried = blind_scores(trainer, tok, data, nt, pre, texts, sd, n_tok, heads, 0 if kn["rlsd"] == "1" else K) if sd and lam > 0 else ({}, set())
    if K and lam <= 0:
        print(f"[MC][OPSD] step={step} lam=0 (teacher off)", flush=True)
    elif kn["rlsd"] == "1":                      # a223 PFX_RLSD=1: teacher = per-token weight of the outcome adv (`pfx_rlsd`), no KL
        tel.update(pfx_rlsd(data, bl, len(tried - bl.keys()), n_tok, RLSD_LAM0 * lam))
    elif K:                                      # 수정 93 OPSD: 표집 말 크레딧 대신 상위 K 분포 맞춤(손실은 액터 워커, `mc.ref_worker.opsd_loss`)
        if kn["rlsd"] == "kl":                   # 12-07 PFX_RLSD=kl: the same top-K forward also feeds the per-token adv weight (`topk_sampled_lp`)
            tel.update(pfx_rlsd(data, topk_sampled_lp(data, bl, n_tok), len(tried - bl.keys()), n_tok, RLSD_LAM0 * lam))
        tel.update(pfx_opsd(data, bl, len(tried - bl.keys()), n_tok, K, lam))
        if kn["gate"]:                           # 12-08 PFX_OPSD_GATE=outcome: KL only where the group outcome asks for the teacher (`opsd_gate`)
            tel.update(opsd_gate(data, r, [ix for ix in _groups(nt).values() if ix[0] not in drop], topk_sampled_lp(data, bl, n_tok), n_tok))
        if trainer is not None:                # 보고 줄은 학습(update_actor) 뒤 `MCTrainer._update_actor` 가 찍는다(KL 계기가 그때 나온다)
            trainer.mc_opsd = (int(tel["ds_rows"]), int(tel["opsd_tokens"]), *((tc, sum(rb[i] for i in bl), sum(not rb[i] for i in bl)) if tc else ()), *tel.get("gate_n", ()))
    if (bw := kn["bw"]) != 1.0:   # 수정 43: 맞은 첫 답을 뒤집어 실패 = 결과 벌 × bw(곱)
        pw, brk = tel.setdefault("pfx_weights", {}), break_rows(rows[""], r, n_tok, cut)
        pw.update({i: [bw * v for v in pw.get(i, [1.0] * n_tok[i])] for i in brk})
        tel["pfx_break_rows"] = float(len(brk))
    if trunc != "keep":             # 수정 36: 가드는 학습에 들어가는 행만(`pfx_guard`, 옛 키는 비교용으로 그대로)
        for key, rs in rows.items():
            per = per_problem([x for i, x in enumerate(rs) if i not in cut])["break_right"]   # 10-26: zero 에서도 잘린 행 제외(길이≠망침, 0929 H4c)
            tel[f"{key}pfx_break_right_live"] = sum(per.values()) / len(per) if per else float("nan")
    if drop:                        # 잘린 행 adv 0(외톨이 묶음이라 곱 재배분 대상도 아니다) — 손실 마스크도 뺀다
        tel["pfx_weights"] = {**(tel.get("pfx_weights") or {}), **{i: [0.0] * n_tok[i] for i in drop}}
        tel["pfx_drop"] = drop
    print(f"[MC][PFX] step={step} informative={int(tel['pfx_informative_n'])}/{int(tel['pfx_groups'])} "
          f"fix_rows={int(tel['pfx_fix_rows'])} wrong_rows={int(nw)}/{B} cut={len(cut)} rep={int(tel.get('rep_rows', 0))} "
          f"break={int(tel.get('pfx_break_rows', 0))}", flush=True)
    dump_pfx(step, nt, texts, r, [x["final_correct"] for x in rows["gold_"]], [x["trunc"] for x in rows[""]])
    print(f"[MC][IDS] step={step} idx={','.join(str(i) for i in dict.fromkeys(col(nt, 'problem_idx')))}", flush=True)   # [A151] 스텝별 문제 순서(팔 간 대조)
    _log(step, spec, lbl, tel)
    return tlr, credit, tel


def dump_pfx(step, nt, texts, r, gold_ok, trunc) -> None:
    """스텝마다 `${MC_CKPT_DIR}/pfx_rollouts.jsonl` 에 이어 쓰기 행을 덧붙인다(추가 forward 없음) — 같은 앞부분의 고친/못 고친 이어 쓰기를 뒤의 내부 신호(PMI) 진단이 읽는다. resume 으로 다시 돈 스텝은 중복될 수 있다."""
    from mc.trainer import col  # noqa: PLC0415
    d = os.environ.get("MC_CKPT_DIR")
    if not d:
        return
    try:
        pid, pix, lab, fa = (col(nt, k) for k in ("pfx_id", "problem_idx", "label", "first_answer"))
        with open(Path(d) / "pfx_rollouts.jsonl", "a") as fh:
            fh.writelines(json.dumps({"step": int(step), "uid": str(pid[i]), "problem_idx": int(pix[i]), "label": str(lab[i]), "first_answer": str(fa[i]),
                                      "text": texts[i], "r": r[i], "gold_correct": bool(gold_ok[i]), "trunc": bool(trunc[i])},
                                     ensure_ascii=False) + "\n" for i in range(len(texts)))
    except Exception as e:
        print(f"[MC] pfx_rollouts 기록 실패: {type(e).__name__}: {e}", flush=True)


_LOG_KEYS = ("pfx_wrong_rows", "pfx_right_rows", "informative_groups", "pfx_informative_n", "pfx_fix_rows", "pfx_r",
             "gold_pfx_acc", *(f"{g}pfx_{n}" for g in ("", "gold_") for n in ("reopen_wrong", "revise_wrong", "fix_wrong", "reopen_right", "break_right")),
             "pfx_tokens", "pfx_trunc", "pfx_break_right_live")


def _log(step, spec: dict, lbl, tel: dict) -> None:
    """스텝당 한 줄(PFX 계기 — 옛 로그와 같은 키 이름) + PFX 파괴 가드(사유는 `tel["abort"]`)."""
    body = " ".join(f"{k}={tel[k]:.4f}" for k in _LOG_KEYS if k in tel)
    print(f"[MC] step={step} term={spec['term']} label={lbl} om=group {body}", flush=True)
    HISTORY.append({"step": int(step), **{k: v for k, v in tel.items() if isinstance(v, (int, float))}})
    if why := pfx_guard(HISTORY):   # 첫 답이 프롬프트에 고정이라 사행·파괴율 규칙은 없고 이 가드 하나뿐
        write_aborted(f"step={step} {why}")
        tel["abort"] = why


def fork_head(tok, problem: str, prefix: str) -> list[int]:
    """선생님 문맥 ids = 문제 프롬프트 + 약속 앞부분 — 눈 가린 나·선생님 문맥 모드·분석 스크립트 공용. `MC_THINK=1`(11-06): 학생 앞부분은 "<think>\\n…" 으로 열리므로 그 여는 말이 없는 머리(눈 가린 "")에 붙여 같은 모드로 읽힌다."""
    from mc import context as ctx  # noqa: PLC0415
    if ctx.think_on() and not prefix.startswith("<think>"):
        prefix = ctx.THINK_OPEN + prefix
    return _enc(tok, ctx.turn1_prompt(tok, problem, ctx.head_variant())) + tok.encode(prefix, add_special_tokens=False)


def tree(head: list[int], resp: list[int]) -> tuple:
    """(접두, [(t, 토큰열, m)]) — head 뒤 resp 의 토큰별 log p 한 블록(`ref_tree_score`/`score_trees` per_token)."""
    return head, [(len(head) - 1, [head[-1]] + resp, len(resp))]


def _groups(nt) -> dict:
    """uid → 행 번호들(수정 32c mask: 잘린 행은 고유 uid → 외톨이 묶음이라 비교군 형제 선택에서 빠진다)."""
    g: dict = {}
    for i, u in enumerate(nt["uid"]):
        g.setdefault(str(u), []).append(i)
    return g


# ── 수정 98 PFX_TEACHER_CTX ────────────────────────────────────────────────────
DOUBT = "\n\nHmm, I'm not confident in this answer. Let me find the mistake.\n\n"   #: doubt 선생님 문맥 끝(앞부분 뒤) — 학생 이어쓰기가 시작하는 자리 바로 앞
TCTX_MIN = 1   #: 이어쓰기가 이보다 짧은 행은 선생님 채점에서 뺀다(k 뒤 말이 ≥ 1 개 남으므로 사실상 모든 행)


def tctx_k(tok, y: list[int]) -> int:
    r"""창 시작 k(이어쓰기 말 수) — 앞 8 말 중 decode(y[:t]) 가 «\n\n» 을 처음 품는 t, 없으면 «$»(열린 디스플레이를 학생이 닫는 곳)를 처음 품는 t, 없으면 0. 끝 말(EOS) 하나는 항상 남긴다."""
    ds = [tok.decode(y[:t]) for t in range(1, min(8, len(y)) + 1)]
    return min(next((t for t, d in enumerate(ds, 1) if "\n\n" in d), next((t for t, d in enumerate(ds, 1) if "$" in d), 0)), max(len(y) - 1, 0))


def tctx_mode() -> str:
    """`PFX_TEACHER_CTX` = doubt|blind|route|same|other(비면 꺼짐 = 원판 OPSD; same = 학생 문맥 그대로·쪽지 없음, 통제군; other = 12-04 위약: blind 인데 같은 배치의 다른 문제). route 는 행의 `route_blind` 가 참이면 blind, 아니면 doubt."""
    m = (os.environ.get("PFX_TEACHER_CTX") or "").strip().lower()
    if m not in ("", "doubt", "blind", "route", "same", "other"):
        raise ValueError(f"[MC] PFX_TEACHER_CTX={m!r} — doubt|blind|route|same|other")
    return m


def teacher_heads(tok, data, nt, rows, n_tok, pre, gold, trainer, step, tc, note="") -> tuple[list, dict, dict]:
    r"""PFX_TEACHER_CTX=doubt|blind|route|same|other(수정 98, `tctx_mode`) → (선생님 행, 행 → (머리 ids, 창 시작 k, 읽기 시작 말), 행 → blind 여부). 모든 행 · 창 [k, n)(`tctx_k`, gold 선택 없음, 잘린 행 포함). doubt: 프롬프트 + 앞부분 + y[:k] + 의심 줄 뒤 y[k:] · blind: 문제만(+PFX_BLIND_NOTE), y[0:] · same: 학생 문맥 그대로 · other: blind 인데 같은 배치의 다른 문제(위약, `derange`) · route: 행의 `route_blind`."""
    from mc.trainer import col  # noqa: PLC0415
    B, probs, pu = len(rows), col(nt, "problem"), col(nt, "problem_uid")
    route = col(nt, "route_blind") if tc == "route" else [tc in ("blind", "other")] * B
    sd = [i for i in range(B) if rows[i]["cls"] != "none" and n_tok[i] >= TCTX_MIN]
    if tc == "other":
        m, own = derange([str(u) for u in pu], int(getattr(getattr(trainer, "config", None), "data", {}).get("seed") or 0), step), probs
        probs = [dict(zip(map(str, pu), own))[m[str(u)]] for u in pu]
        print(f"[MC][PLACEBO] step={step} rows={len(sd)} differ={sum(probs[i] != own[i] for i in sd) / max(1, len(sd)):.3f}", flush=True)
    rb, heads = {i: bool(route[i]) for i in sd}, {}
    for i in sd:
        k = tctx_k(tok, y := [int(x) for x in data.batch["responses"][i, :n_tok[i]]])
        heads[i] = (fork_head(tok, probs[i] + note.replace("{G}", str(gold[i])), ""), k, 0) if rb[i] else (fork_head(tok, probs[i], pre[i]), k, 0) if tc == "same" else (fork_head(tok, probs[i], pre[i]) + y[:k] + tok.encode(DOUBT.lstrip("\n") if tok.decode(y[:k]).endswith("\n\n") else DOUBT, add_special_tokens=False), k, k)
    return sd, heads, rb


DS_FRONT = 16   #: 수정 51 — 앞 말 보호(«Wait, let me…» 구조 인공물)


def ds_rows(rows, n_tok, drop, cls) -> list[int]:
    """눈 가린 나가 채점할 수 있는 행 — 첫 답 부류 cls · 학습에 남음 · 앞 DS_FRONT 말보다 긺."""
    return [i for i, x in enumerate(rows) if x["cls"] in cls and i not in drop and n_tok[i] > DS_FRONT]


def ds_span(tok, texts, data, n_tok, i) -> tuple[int, int]:
    """눈 가린 나·곱 재가중이 채점하는 이어쓰기 구간 [DS_FRONT, j1) — j1 = 마지막 박스 끝·반복 시작(`loop_char`) 중 앞(응답 말 번호)."""
    t, resp = texts[i], [int(x) for x in data.batch["responses"][i, :n_tok[i]]]
    sp, e = boxed_spans(t), loop_char(t)
    return DS_FRONT, min(n_tok[i], char_to_tok(tok, resp, min(sp[-1][2] if sp else len(t), e if e is not None else len(t))))


def blind_scores(trainer, tok, data, nt, pre, texts, idx, n_tok, heads: dict | None = None, topk: int = 0) -> tuple[dict, set]:
    r"""눈 가린 나(수정 51) 채점 — 행 i → (j0, j1, log π_ref(y_t | 문제 + FACT_TMPL(X)) 말 목록; 수정 74 policy 는 11-19 삭제), X = 앞부분의 답. `heads`(수정 98) = 행 → (선생님 문맥 ids, 창 시작 k, 읽기 시작 r0)(기본 머리 대신; 그 행은 y[r0:] 를 읽고 창은 [k, n)). `topk`(수정 93) > 0 이면 목록 대신 (ids[m, K] int, log p[m, K]) — 트리 시작(응답 말 n−m)부터. 둘째 값 = 요청한 행(oom 계기)."""
    from mc import context as ctx  # noqa: PLC0415
    from mc.trainer import col, ref_tree_score  # noqa: PLC0415
    probs, spans, trees = col(nt, "problem"), [], []
    for i in idx:
        h, k, r0 = heads[i] if heads else (None, 0, 0)
        j0, j1 = (k, n_tok[i]) if h else ds_span(tok, texts, data, n_tok, i)
        if j1 - j0 >= 1:
            spans.append((i, j0, j1))
            trees.append(tree(h or fork_head(tok, probs[i] + ctx.FACT_TMPL.format(answer=boxed_answer(pre[i]) or ""), ""), [int(x) for x in data.batch["responses"][i, :n_tok[i]]][r0:]))
    lps = ref_tree_score(trainer, trees, per_token=True, **({"topk": topk} if topk else {})) if trees else []
    return {i: (j0, j1, lp) for (i, j0, j1), lp in zip(spans, lps) if lp is not None}, {x[0] for x in spans}


def pfx_opsd(data, bl: dict, n_oom: int, n_tok, K: int, lam: float = 1.0) -> dict:
    r"""수정 93 OPSD(On-Policy Self-Distillation, arXiv 2601.18734) — 옛 `pfx_distill`(11-19 삭제)과 같은 행·창·선생님(눈 가린 나, 정답 쪽지 없음)이되 표집한 말 하나의 크레딧(c_t) 대신 말마다 선생님 상위 K 분포를 배치에 싣는다: `opsd_ids` [B, T, K] int32 · `opsd_lp` [B, T, K] fp16(선생님 log p) · `opsd_mask` [B, T] (창 안 1). 손실 λ·Σ_창 KL(p̂_T‖p_S)/(응답 말 수)는 액터 워커가 더한다(`mc.ref_worker.opsd_loss`). 결과 GRPO adv 는 그대로 — 가산 크레딧 없음."""
    import torch  # noqa: PLC0415
    ref = data.batch["responses"]
    B, T = ref.shape
    ids, lp, m = torch.zeros(B, T, K, dtype=torch.int32), torch.zeros(B, T, K, dtype=torch.float16), torch.zeros(B, T)
    for i, (j0, j1, (ti, tl)) in bl.items():
        s = n_tok[i] - len(ti)   # 트리 시작(응답 말 번호): 0(원판·blind·same)/k(doubt)
        ids[i, j0:j1], lp[i, j0:j1], m[i, j0:j1] = ti[j0 - s:j1 - s].int(), tl[j0 - s:j1 - s].half(), lam
    data.batch["opsd_ids"], data.batch["opsd_lp"], data.batch["opsd_mask"] = ids.to(ref.device), lp.to(ref.device), m.to(ref.device)
    return {"ds_rows": float(len(bl)), "ds_oom": float(n_oom), "opsd_tokens": float((m > 0).sum()), "opsd_lam": lam}


def topk_sampled_lp(data, bl: dict, n_tok) -> dict:
    """PFX_RLSD=kl: top-K rows (j0, j1, (ids, lp)) → `pfx_rlsd` rows (j0, j1, lp list) of the sampled tokens; a token outside the top K gets the smallest of the K log p's (an upper bound on its true log p)."""
    hit = lambda i, ti: ti.long() == data.batch["responses"][i, n_tok[i] - len(ti):n_tok[i]].cpu().long()[:, None]   # noqa: E731
    return {i: (j0, j1, tl.float().gather(1, h.int().argmax(1, keepdim=True))[:, 0].where(h.any(1), tl.float().min(1).values).tolist()) for i, (j0, j1, (ti, tl)) in bl.items() for h in [hit(i, ti)]}


def opsd_gate(data, r: list, gix: list, slp: dict, n_tok) -> dict:
    """PFX_OPSD_GATE=outcome (12-08), per GRPO group gix (uid rows; PFX_TRUNC=mask cut rows left out; mixed = `informative`, > 1 distinct r): all r > .5 → `opsd_mask` 0 · all r ≤ .5 → KL as is · mixed → `gate_sign` [B, T] = sign(r − group mean) (= 0 → mask 0) and `gate_lp` [B, T] = teacher log p of the sampled token (slp = `topk_sampled_lp`); the actor keeps a KL token only where sign·(lp_T − lp_S) > 0 (`mc.ref_worker.opsd_loss`)."""
    import torch  # noqa: PLC0415
    m, n = data.batch["opsd_mask"], [0, 0, 0]
    sg, tl = torch.zeros(m.shape), torch.zeros(m.shape)
    for ix in gix:
        v = [r[i] for i in ix]; mu, k = sum(v) / len(v), 2 if len(set(v)) > 1 else int(v[0] <= 0.5)   # noqa: E702
        n[k] += 1
        for i in ix:
            sg[i] = s = (r[i] > mu) - (r[i] < mu) if k == 2 else 0
            m[i] *= float(k == 1 or s != 0)
    for i, (j0, j1, lp) in slp.items():
        tl[i, j0:j1] = torch.as_tensor(lp[j0 - n_tok[i] + len(lp):j1 - n_tok[i] + len(lp)], dtype=torch.float32)
    data.batch["gate_sign"], data.batch["gate_lp"] = sg.to(m.device), tl.to(m.device)
    return {"gate_n": tuple(n)}


RLSD_LAM0 = 0.5   #: a223 — published RLSD rlsd_lambda_init: m = .5 × λ (λ = 1 without PFX_OPSD_DECAY → m constant)


def pfx_rlsd(data, bl: dict, n_oom: int, n_tok, m0: float) -> dict:
    r"""PFX_RLSD=1 (a223, ported 12-06): instead of the top-K KL, ship the blind teacher's log p of each sampled token (`rlsd_lp` [B, T]) and the weight m (`rlsd_mask` [B, T], m0 inside the window [k, n), 0 outside); the actor rescales the outcome adv per token (`mc.ref_worker.rlsd_adv`)."""
    import torch  # noqa: PLC0415
    ref = data.batch["responses"]
    tl, m = torch.zeros(ref.shape), torch.zeros(ref.shape)
    for i, (j0, j1, lp) in bl.items():
        s = n_tok[i] - len(lp)   # tree start (response token): blind 0
        tl[i, j0:j1], m[i, j0:j1] = torch.as_tensor(lp[j0 - s:j1 - s], dtype=torch.float32), m0
    data.batch["rlsd_lp"], data.batch["rlsd_mask"] = tl.to(ref.device), m.to(ref.device)
    return {"ds_rows": float(len(bl)), "ds_oom": float(n_oom), "rlsd_lam": m0, "rlsd_tokens": float((m > 0).sum())}


def same_ans(a: str, b: str) -> bool:
    """답 동치(글자 같음 또는 수학 동치) — 반복(`loop_char`)·분석 스크립트 공용."""
    return a.strip() == b.strip() or bool(grade_answer(a, b))


LOOP_RUN = 3   #: 수정 42/43 — 같은 답(동치) 박스 연속 3번 = 쓸데없는 확인 시작(평가 «같은 답 3번 멈춤» 모의: 손실 ≈0, 0929)
REP_CAP = 0.1  #: 수정 43 — 반복 벌 총량 ≤ 결과 adv 대비 몫(`trainer.add_span_credit` — 고치기 신호가 늘 주인)


def loop_char(text: str) -> int | None:
    """같은 답(동치) 박스가 연속 LOOP_RUN 번째로 닫힌 글자 뒤(없으면 None) — 그 뒤 말 = 쓸데없는 반복 확인."""
    run, prev = 0, None
    for a, _, e in boxed_spans(text):
        run = run + 1 if prev is not None and same_ans(a, prev) else 1
        if run >= LOOP_RUN:
            return e
        prev = a
    return None


def loop_points(tok, data, texts, n_tok) -> dict:
    """행 → `loop_char` 자리의 말 번호(행 끝 전만) — 반복 벌(`pfx_rep`)의 자리."""
    return {i: j for i, t in enumerate(texts) if n_tok[i] > 0 and (e := loop_char(t)) is not None
            and (j := char_to_tok(tok, [int(x) for x in data.batch["responses"][i, :n_tok[i]]], e)) < n_tok[i]}


def pfx_rep(lp: dict, n_tok, c: float, credit: dict, drop: list) -> dict:
    r"""수정 43 — 이어쓰기마다 반복 자리(`loop_points`) 뒤 토큰에만 −c 가산(끝낸 행·잘린 행 모두: 잘린 행이 벌을 피하는 구멍(H4c 실패 원인)을 막고, 행 전체 벌(L 실패 원인) 대신 반복 구간만). 잘린(drop) 행은 결과 adv 0 이지만 그 구간은 손실에 남긴다(`pfx_keep_from`)."""
    for i, j0 in lp.items():
        credit[i] = (j0, [-c] * (n_tok[i] - j0))
    share = [(n_tok[i] - j0) / n_tok[i] for i, j0 in lp.items()]
    return {"credit_cap": REP_CAP, "pfx_keep_from": {i: j0 for i, j0 in lp.items() if i in drop}, "rep_rows": float(len(lp)),
            "rep_tail_share": sum(share) / len(share) if share else float("nan")}
