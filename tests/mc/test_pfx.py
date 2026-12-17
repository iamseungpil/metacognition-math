"""SPONT_PFX(0923) — 앞부분 재시작 수정: 빌더(분리·자름·LOO 라벨·균형) · 보상(새 박스 없으면 앞부분 답) ·
계기(`mc.probe.score` 와 같은 자) · 프롬프트(verl 에이전트 루프가 앞부분을 prompt_ids 에 붙인다) · 가드."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch

from mc import pool as P
from mc.context import VARIANTS
from mc import train_hook as H
from mc.probe import score

TOK_PATH = Path(__import__("scripts.exp.paths", fromlist=["P"]).P["models"]) / "Qwen3-4B-Instruct-2507"
PLEN = 2

class _Tok:
    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(int(i)) for i in ids)
    def encode(self, s, add_special_tokens=False):
        return [ord(c) for c in s]

def _tr(step=1):
    """훅이 읽는 트레이너 대역 — algorithm.math_arm = SPONT_PFX."""
    return type("Tr", (), {"config": type("C", (), {"algorithm": type("A", (), {"math_arm": "SPONT_PFX"})()})(), "global_steps": step})()

def _texts():
    """(문제, 롤아웃) 합성 — p0: 최종 [3,7,7,7] · p1: 전부 다른 답(라벨 None) · p2: 비선별 · 무박스 1."""
    def row(p, uid, text, sel=True):
        sp = P.first_spans(text)
        return {"problem_idx": p, "uid": uid, "problem": f"Q{p}", "gold": "7", "text": text,
                "first_answer": sp[0][0] if sp else "", "final_answer": sp[-1][0] if sp else "",
                "selected": sel}
    return [row(0, "u0", r"a \boxed{3} ok"), row(0, "u0", r"b \boxed{5} hmm \boxed{7}"),
            row(0, "u0", r"c \boxed{7} chk"), row(0, "u0", r"d \boxed{7}"),
            row(1, "u1", r"\boxed{1}"), row(1, "u1", r"\boxed{2}"), row(1, "u1", r"\boxed{3}"),
            row(1, "u1", "no box"),
            row(2, "u2", r"\boxed{9}", False), row(2, "u2", r"\boxed{9}", False)]

class _OffTok:     # 오프셋만 흉내 — `}\n` 을 한 토큰으로 낸다
    def __call__(self, text, **_):
        cuts = [0] + [i + 2 for i in range(len(text) - 1) if text[i:i + 2] == "}\n"] + [len(text)]
        return {"offset_mapping": [(a, b) for a, b in zip(cuts, cuts[1:]) if a < b]}

def test_first_box_cut_moves_to_token_end():
    t = "x \\boxed{5}\nmore \\boxed{7}"
    assert P.first_box_cut(t) == t.index("}") + 1                    # 문자 자리
    assert P.first_box_cut(t, _OffTok()) == t.index("}") + 2            # `}\n` 토큰 끝(정책이 서는 경계)

def _build(tmp_path, probe_uids=(), val_problems=("V",)):
    base = tmp_path / "pool"
    Path(str(base) + ".texts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in _texts()))
    pd.DataFrame([{"problem": f"Q{p}", "gold": "7", "prompt": [{"role": "system", "content": VARIANTS["plain"]}],
                   "extra_info": {"level": "Level 5"}} for p in range(3)]).to_parquet(
        str(base) + ".parquet")
    (tmp_path / "sel.json").write_text(json.dumps([{"uid": u} for u in probe_uids]))
    pd.DataFrame({"problem": list(val_problems)}).to_parquet(tmp_path / "val.parquet")
    out, bs = tmp_path / "pfx.parquet", tmp_path / "box_scores.jsonl"
    bs.write_text("".join(json.dumps({"uid": r["uid"], "selected": r["selected"], "boxes": [{"k": 0, "cut": sp[0][2], "answer": sp[0][0], "commit_weight": 1.0}]}) + "\n"
                          for r in _texts() if (sp := P.first_spans(r["text"]))))
    P.main(["--pfx_from", str(base) + ".texts.jsonl", "--commit_scores", str(bs), "--no_veto", "--probe_selection", str(tmp_path / "sel.json"),
            "--val", str(tmp_path / "val.parquet"), "--out", str(out), "--model_path", str(TOK_PATH)])
    return out

def test_builder_disjointness_and_schema(tmp_path, monkeypatch):
    monkeypatch.setenv("PROMPT_VARIANT", "plain")
    out = _build(tmp_path, probe_uids=("u2",))                       # 비선별 문제만 탐침에 → 통과
    df = pd.read_parquet(out)
    e = df["extra_info"][0]
    assert len(df) == 7 and e["level"] == "Level 5" and e["prefix"] == r"a \boxed{3}"
    assert set(e) >= {"pfx_id", "problem_uid", "problem_idx", "label", "first_answer", "first_wrong"}
    assert json.loads(out.with_suffix(".summary.json").read_text())["n_rows"] == 7
    for kw in ({"probe_uids": ("u0",)}, {"val_problems": ("Q0",)}):     # 겹치면 즉사
        with pytest.raises(SystemExit):
            _build(tmp_path, **kw)

def test_pfx_screen_keeps_only_mixed_prefixes(tmp_path, monkeypatch):
    monkeypatch.setenv("PROMPT_VARIANT", "plain")
    src = _build(tmp_path)                                            # 7행(선별 문제의 박스 있는 롤아웃 전부)
    sel = tmp_path / "sel_screen.json"
    P.main(["--pfx_screen", str(src), "--out", str(sel)])
    s = json.loads(sel.read_text())
    e0 = pd.read_parquet(src)["extra_info"][0]
    assert len(s) == 7 and s[0]["gold"] == e0["label"] and s[0]["first_correct"] == (not e0["first_wrong"])
    texts = tmp_path / "texts.jsonl"                                 # pid 0: 섞임 · 1: 전부 1 · 2: 전부 0 · 3: 섞임
    rs = [(0, 1), (0, 0), (1, 1), (1, 1), (2, 0), (2, 0), (3, 0), (3, 1)]
    texts.write_text("".join(json.dumps({"pid": i, "final_correct": bool(c)}) + "\n" for i, c in rs))
    out = tmp_path / "keep.parquet"
    P.main(["--pfx_screen", str(src), "--screen_texts", str(texts), "--out", str(out)])
    kept = pd.read_parquet(out)
    assert len(kept) == 2 and list(kept["extra_info"].map(lambda e: e["prefix"])) == [
        pd.read_parquet(src)["extra_info"][i]["prefix"] for i in (0, 3)]

# ── 보상·계기 ────────────────────────────────────────────────────────────────
#: (앞부분, 라벨, 이어 쓰기) — 한 앞부분 K=2 씩, gold 는 전부 "7".
CASES = [(r"x \boxed{3}", "7", " so the answer stays."),               # 오답·새 박스 없음 → 3 → r 0
         (r"x \boxed{3}", "7", r" wait redo \boxed{7}"),                # 고침 → r 1
         (r"y \boxed{7}", "7", " done."),                               # 정답 유지 → r 1
         (r"y \boxed{7}", "7", r" hmm \boxed{4}"),                      # 깨뜨림 → r 0
         (r"z \boxed{5}", "5", " fine."),                               # 라벨(다수결) 5 ≠ gold 7
         (r"z \boxed{5}", "5", r" check \boxed{5}")]

class _PfxBatch:
    def __init__(self, cases=CASES):
        conts = [c for *_, c in cases]
        w = max(len(t) for t in conts)
        self.batch = {"prompts": torch.zeros(len(conts), PLEN, dtype=torch.long),
                      "responses": torch.as_tensor([[ord(c) for c in t] + [0] * (w - len(t))
                                                    for t in conts], dtype=torch.long),
                      "attention_mask": torch.as_tensor([[1] * (PLEN + len(t)) + [0] * (w - len(t))
                                                         for t in conts], dtype=torch.long)}
        a0 = [(P.first_spans(p) or [("",)])[0][0] for p, *_ in cases]   # prefix "" = plain full-solution row (PFX_MIX)
        ei = [{"prefix": p, "label": lab, "first_wrong": not P.grade_answer(a0[i], lab),
               "problem_uid": f"q{i // 2}", "pfx_id": f"q{i // 2}:0", "problem_idx": i // 2,
               "first_answer": a0[i]} for i, (p, lab, _) in enumerate(cases)]
        self.non_tensor_batch = {"uid": [f"g{i // 2}" for i in range(len(cases))],
                                 "gold": ["7"] * len(cases), "extra_info": ei}
    def __len__(self):
        return len(self.batch["responses"])

@pytest.fixture
def pfx_env(monkeypatch, tmp_path):
    for k, v in {"OUTCOME_MODE": "group", "LABEL": "majority", "MC_CKPT_DIR": str(tmp_path)}.items():
        monkeypatch.setenv(k, v)
    H.HISTORY.clear()
    yield tmp_path
    H.HISTORY.clear()

def test_reward_final_is_prefix_answer_without_new_box_and_grpo(pfx_env, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "CASES_U", CASES)
    _pfx_run(monkeypatch)
    tlr, adv = _LAST["d"].batch["token_level_rewards"], _LAST["d"].batch["advantages"]
    assert tlr.sum(-1).tolist() == [0.0, 1.0, 1.0, 0.0, 1.0, 1.0]     # 새 박스 없음 = 앞부분 답
    L = [len(c) for *_, c in CASES]
    assert all(tlr[i, L[i] - 1] == tlr[i].sum() for i in range(6))     # 마지막 유효 토큰에만
    assert adv[1, 0] > 0 > adv[0, 0] and adv[2, 0] > 0 > adv[3, 0]      # 같은 앞부분 안 GRPO
    assert adv[4].abs().max() == 0 and adv[5].abs().max() == 0          # r 상수 그룹 → 0
    dump = [json.loads(x) for x in (pfx_env / "pfx_rollouts.jsonl").read_text().splitlines()]
    assert [x["r"] for x in dump] == [0.0, 1.0, 1.0, 0.0, 1.0, 1.0] and dump[4]["gold_correct"] is False
    assert dump[1]["uid"] == "q0:0" and dump[1]["text"] == CASES[1][2] and dump[0]["step"] == 1

def test_mc_scorer_plugin_replaces_grader(pfx_env, monkeypatch):   # 12-10 code track: MC_SCORER=module:obj — batch sees every row's ref, first_ok sets the class, score the reward
    seen = []; monkeypatch.setattr(sys.modules[__name__], "_FAKE", __import__("types").SimpleNamespace(first_ok=lambda p, r: False, batch=lambda p, t, r: seen.extend(r), score=lambda p, c, r: {**score(p, c, r), "final_correct": True, "broke": False}), raising=False); monkeypatch.setenv("MC_SCORER", f"{__name__}:_FAKE")   # noqa: E702
    assert (tel := H.token_rewards(_PfxBatch(), _Tok(), _tr(), 3)[2])["pfx_r"] == 1.0 and seen == [lab for _, lab, _ in CASES] and tel["pfx_wrong_rows"] == 6 and tel["pfx_fix_wrong"] == 1.0

def test_telemetry_matches_probe_score(pfx_env, capsys):
    _, credit, tel = H.token_rewards(_PfxBatch(), _Tok(), _tr(), 3)
    assert credit == {} and tel["v5_mode"] == "pfx"
    assert "[MC][IDS] step=3 idx=0,1,2" in capsys.readouterr().out                # [A151] 스텝별 문제 순서 기록
    assert tel["pfx_wrong_rows"] == 2 and tel["pfx_right_rows"] == 4
    assert tel["informative_groups"] == pytest.approx(2 / 3)
    s = [score(p, c, lab) for p, lab, c in CASES]
    assert tel["pfx_reopen_wrong"] == 0.5 and tel["pfx_fix_wrong"] == s[1]["final_correct"] / 2
    assert tel["pfx_revise_wrong"] == 0.5 and tel["pfx_break_right"] == pytest.approx((0.5 + 0.0) / 2)   # 문제별 평균의 평균(탐침과 같다)
    gs = [score(p, c, "7") for p, _, c in CASES]                        # gold_: 문제 q2 는 첫 답 오답
    assert tel["gold_pfx_fix_wrong"] == pytest.approx((gs[1]["final_correct"] / 2 + (gs[4]["final_correct"] + gs[5]["final_correct"]) / 2) / 2)
    assert tel["pfx_tokens"] == pytest.approx(sum(sum(len(c) for *_, c in CASES[2 * q:2 * q + 2]) / 2 for q in range(3)) / 3)

# ── 중단 가드 ────────────────────────────────────────────────────────────────
def test_pfx_guard_break_right_baseline_and_abs_limit(tmp_path, monkeypatch):
    crash = [{"gold_r1_acc": 0.9 - 0.1 * i, "destroy": 0.1 * i, "pfx_break_right": 0.02}
             for i in range(12)]
    assert H.pfx_guard(crash) is None                          # 첫 답 규칙 ①~⑤ 면제
    rise = [{"pfx_break_right": v} for v in (0.01, 0.01, 0.01, 0.08, 0.09, 0.10)]
    assert "pfx_break_right" in H.pfx_guard(rise)              # 기준 .01 → 하한 .05 초과
    assert H.pfx_guard(rise[:2]) is None                       # 3스텝 전엔 판정 없음
    assert H.pfx_guard(rise + [{"pfx_break_right": float("nan")}])   # NaN 스텝은 건너뛴다
    hi = [{"pfx_break_right": 0.0, "gold_pfx_break_right": v} for v in (0.12, 0.13, 0.12, 0.14, 0.13, 0.12)]
    assert H.pfx_guard(hi) is None                             # base 부터 높은 gold 파괴 = 헛발동 없음
    dbl = hi[:3] + [{"pfx_break_right": 0.0, "gold_pfx_break_right": v} for v in (0.30, 0.28, 0.31)]
    assert "gold_pfx_break_right" in H.pfx_guard(dbl)          # 기준선 2배 초과 → 멈춤
    monkeypatch.setenv("MC_CKPT_DIR", str(tmp_path))
    assert H.pfx_guard(hi[:3]) is None and (tmp_path / "FIRST_REF_PFX.json").is_file()
    assert "gold_pfx_break_right" in H.pfx_guard(dbl[3:])      # resume: 기준선은 파일에서
    art = [{"pfx_break_right": v, "pfx_break_right_live": 0.0} for v in (0.0, 0.0, 0.0, 0.12, 0.13, 0.12)]
    assert H.pfx_guard(art) is None                            # 수정 36: 잘린 행 «망침» 만 오르면 헛울리지 않음
    assert "pfx_break_right_live" in H.pfx_guard(art[:3] + [{"pfx_break_right_live": 0.1}] * 3)
    (tmp_path / "FIRST_REF_PFX.json").unlink()                                  # PFX_GUARD_ABS(수정 53): 씨앗 무관 절대 한계 — 2 배 규칙이 놓치는 상승
    steps = [{"pfx_break_right_live": v} for v in (.10, .10, .10, .15, .15, .15)]
    assert H.pfx_guard(steps) is None                                           # 2 × 기준선 .10 = .20 > .15
    (tmp_path / "FIRST_REF_PFX.json").unlink()
    monkeypatch.setenv("PFX_GUARD_ABS", "0.12")
    assert "0.1200" in H.pfx_guard(steps)                                       # 절대 한계 .12 < .15
    (tmp_path / "FIRST_REF_PFX.json").unlink()
    assert H.pfx_guard([{"pfx_break_right_live": v} for v in (.20, .10, .10)]) is None   # 수정 85b: 스텝 1(학습 전) 튐만으로는 울리지 않음

# ── 프롬프트: verl 에이전트 루프가 앞부분을 prompt_ids 에 붙인다 ─────────────────
@pytest.mark.skipif(not TOK_PATH.exists(), reason="토크나이저 없음")
def test_prompt_is_template_plus_prefix(tmp_path, monkeypatch):
    pytest.importorskip("verl")
    from omegaconf import OmegaConf
    from transformers import AutoTokenizer
    from verl.utils.dataset.rl_dataset import RLHFDataset
    from mc import context as ctx
    from mc import trainer as T
    monkeypatch.setenv("PROMPT_VARIANT", "plain")
    tok = AutoTokenizer.from_pretrained(str(TOK_PATH))
    pre = "Let me compute. 2+2 = 4, so\n\\[\n\\boxed{4}"
    pq = tmp_path / "one.parquet"
    pd.DataFrame([{"data_source": "math_meta", "problem": "What is 2+2?", "gold": "4",
                   "prompt": ctx.build_math_prompt("What is 2+2?", "plain"),
                   "extra_info": {"prefix": pre, "label": "4"}}]).to_parquet(pq)
    item = RLHFDataset(str(pq), tok, OmegaConf.create({
        "max_prompt_length": 512, "filter_overlong_prompts": False, "cache_dir": str(tmp_path),
        "apply_chat_template_kwargs": {"enable_thinking": False}}))[0]
    cls = T.prefix_agent_loop_cls()
    agent = cls.__new__(cls)                     # 서버·설정 없이 프롬프트 조립만(진짜 verl 메서드)
    agent.tokenizer, agent.processor, agent.prompt_length = tok, None, 512
    agent.apply_chat_template_kwargs = {"enable_thinking": False}
    agent.rollout_config = type("R", (), {"prompt_length": 512})()
    agent.mc_prefix = str(item["extra_info"]["prefix"])
    async def build():
        agent.loop = asyncio.get_running_loop()
        return await agent.apply_chat_template(list(item["raw_prompt"]))
    ids = asyncio.run(build())
    text = tok.decode(ids)
    assert text.endswith(pre) and text.count("<|im_start|>assistant") == 1
    assert text == ctx.turn1_prompt(tok, "What is 2+2?", "plain") + pre      # 탐침과 같은 자리
    assert T.check_prompt_lengths(tok, str(pq), 512)["max"] == len(ids)

# ── 공용 배치(길게 되짚는 이어쓰기) · `_pfx_run` = 진짜 verl GRPO 를 거친 훅 ─────────────
FILL = " z" * 200                                                    # 문자 토크나이저 → 400 토큰
_TR = H.token_rewards                                                # 원본(아래 가로채기가 겹치지 않게)
CASES_U = [(r"x \boxed{3}", "7", FILL + r" \boxed{7}"),              # 틀린 첫 답 → 고침(길게 되짚음)
           (r"x \boxed{3}", "7", FILL + r" \boxed{9}"),              # 틀린 첫 답 → 다른 오답(길게 되짚음)
           (r"y \boxed{7}", "7", FILL + r" \boxed{4}"),              # 맞은 첫 답 → 깨짐(길게 되짚음)
           (r"y \boxed{7}", "7", FILL + " done."),                   # 맞은 첫 답 유지(길게 되짚음 — 멈춤·CH 대상)
           (r"w \boxed{3}", "7", FILL + " so it stays."),            # 틀린 첫 답 유지(길게 되짚음)
           (r"w \boxed{3}", "7", " ok.")]                            # 틀린 첫 답 유지(짧음)

_LAST: dict = {}

def _pfx_run(monkeypatch, weight=None, **env):
    pytest.importorskip("verl")
    import verl.trainer.ppo.ray_trainer as rt
    from mc import trainer as T
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    T.CTX["trainer"], T.CTX["tokenizer"] = _tr(), _Tok()
    d = _LAST["d"] = _PfxBatch(CASES_U)
    if weight is not None:
        for e, w in zip(d.non_tensor_batch["extra_info"], weight):
            e["weight"] = w
    box = {}
    monkeypatch.setattr(H, "token_rewards", lambda *a, **k: box.setdefault("o", _TR(*a, **k)))
    T.build_advantage_hook(rt.compute_advantage)(d, adv_estimator="grpo", norm_adv_by_std_in_grpo=True, config=None)
    return d.batch["advantages"].clone(), box["o"]

def test_pfx_row_weight_does_not_scale_loss(pfx_env, monkeypatch):
    """`extra_info.weight`(PFX_WEIGHT_KEY 표집 무게)는 표집기에서만 쓰인다 — 손실 배율은 없다(수정 25)."""
    a1, (_, c1, t1) = _pfx_run(monkeypatch)
    a2, (_, _, t2) = _pfx_run(monkeypatch, weight=[2.0, 2.0, 0.5, 0.5, 1.0, 1.0])
    assert torch.equal(a2, a1) and "row_weight" not in t2
    assert t2["pfx_informative_n"] == 2 and t2["pfx_groups"] == 3 and t2["pfx_fix_rows"] == 1
    assert c1 == {} and "rows" not in t1 and a1[0, :400].abs().sum() > 0   # 가산 손잡이 미설정 → 크레딧 없음

def test_pfx_sampler_draws_by_weight_seeded(monkeypatch):
    import datasets
    from mc import trainer as T
    ei = [{"prefix": "p", "weight": w} for w in (0.1, 0.1, 1.0, 3.0)]
    ds = type("D", (), {"dataframe": datasets.Dataset.from_dict({"extra_info": ei})})()
    cfg = {"seed": 7}
    sm = T.pfx_sampler(cfg, ds)
    draws = [i for _ in range(500) for i in sm]                      # 에폭마다 생성기가 이어진다
    assert len(list(T.pfx_sampler(cfg, ds))) == 4                    # 에폭 길이 = 행 수(스텝 수 불변)
    share = [draws.count(i) / len(draws) for i in range(4)]
    assert share == pytest.approx([0.1 / 4.2, 0.1 / 4.2, 1 / 4.2, 3 / 4.2], abs=0.02)
    assert min(share) > 0                                            # 가지치기 없음
    assert list(T.pfx_sampler(cfg, ds)) == list(T.pfx_sampler(cfg, ds))   # 고정 시드
    monkeypatch.setenv("PFX_WEIGHT_KEY", "w2")
    assert T.pfx_sampler(cfg, ds) is None                            # 무게 없는 parquet → verl 기본 표집기
    bad = type("D", (), {"dataframe": datasets.Dataset.from_dict({"extra_info": [{"w2": -1.0}, {"w2": 1.0}]})})()
    with pytest.raises(ValueError):
        T.pfx_sampler(cfg, bad)

def test_pfx_a0_is_committed_last_box_not_intermediate(pfx_env, monkeypatch):
    """0925 수리: 앞부분에 중간 박스가 있으면(box_k>0) 첫 답 = **마지막** 박스(약속) — 첫 박스로 계급을 매기면 약속한 오답이 «맞은 첫 답을 깼다»로 잡혀 파괴 가드가 헛발동했다(B 50스텝·L 스텝 20)."""
    cases = [(r"mid \boxed{7} so final \boxed{3}", "7", " kept."),       # 약속 = 3(오답), 중간 박스 7 = 정답
             (r"mid \boxed{7} so final \boxed{3}", "7", r" oops \boxed{7}"),
             (r"mid \boxed{2} so final \boxed{7}", "7", " kept."),       # 약속 = 7(정답), 중간 박스 2
             (r"mid \boxed{2} so final \boxed{7}", "7", r" oops \boxed{2}")]
    monkeypatch.setattr(sys.modules[__name__], "CASES_U", cases)
    _, (_, _, tel) = _pfx_run(monkeypatch)
    assert tel["pfx_wrong_rows"] == 2.0 and tel["pfx_fix_rows"] == 1.0 and tel["pfx_break_right"] == pytest.approx(0.5)

def _opsd_batch(monkeypatch, cases, uids):
    """공용 배치 교체 — 묶음 uid · 문제 "Q"(머리 = "P:Q") · old_log_probs −1(선생님 d_t 자리)."""
    monkeypatch.setattr(sys.modules[__name__], "CASES_U", cases)
    real_init = _PfxBatch.__init__
    def init(self, cases=CASES):
        real_init(self, cases)
        self.non_tensor_batch["uid"] = uids
        for e in self.non_tensor_batch["extra_info"]:
            e["problem"] = "Q"
        self.batch["old_log_probs"] = torch.full(self.batch["responses"].shape, -1.0)
    monkeypatch.setattr(_PfxBatch, "__init__", init)
    from mc import context as ctx
    monkeypatch.setattr(ctx, "turn1_prompt", lambda tok, prob, v: "P:" + prob)

def _heads_str(h):
    return "".join(chr(c) for c in h if c < 0x110000)

REP4 = r" \boxed{9} a \boxed{9} b \boxed{9} c \boxed{9} tail"
CASES_DS = [(r"x \boxed{3}", "7", FILL + r" \boxed{7}"), (r"x \boxed{3}", "7", FILL + REP4),   # 틀→맞 · 틀→같은 오답 4번(반복 시작에서 창 끝)
            (r"y \boxed{7}", "7", FILL + " done."), (r"y \boxed{7}", "7", FILL + r" \boxed{4}"),
            (r"w \boxed{3}", "7", " ok."), (r"w \boxed{3}", "7", FILL)]                  # 짧은 행(≤ DS_FRONT) · 틀린 첫 답 유지
UIDS3 = ["g0", "g0", "g1", "g1", "g2", "g2"]

def test_pfx_truncated_continuation_masked_under_trunc_mask(pfx_env, monkeypatch):
    """수정 32/32c(DAPO overlong filtering): 잘린 행 = adv 0(칭찬도 벌도 없음) · 고유 uid 라 GRPO 묶음 평균·std 밖 · 손실 마스크 0(token-mean 분모·KL 밖) · r 은 실제 결과 기록."""
    cases = [(r"y \boxed{7}", "7", FILL + FILL),                          # 잘림(가장 긴 행)
             (r"y \boxed{7}", "7", FILL + " done."),                   # 맞은 첫 답 유지(성공)
             (r"y \boxed{7}", "7", FILL + r" \boxed{4}")]              # 깨짐(실패)
    _opsd_batch(monkeypatch, cases, ["g0"] * 3)
    adv, (tlr, _, tel) = _pfx_run(monkeypatch, PFX_TRUNC="mask")
    assert tel["pfx_cut_rows"] == 1.0 and max(tlr[0]) == 1.0 and tel["pfx_drop"] == [0]  # 실제 결과(첫 답 유지 = 맞음)
    assert tel["pfx_break_right_live"] == pytest.approx(0.5)                                   # 가드 = 잘리지 않은 행만(수정 36)
    assert float(adv[0].abs().sum()) == 0.0 and float(adv[1, 0]) == pytest.approx(-float(adv[2, 0])) == pytest.approx(.7071, rel=1e-3)
    d = _LAST["d"]                                                                # 두 행 묶음과 같은 adv — 잘린 행은 std 밖
    m = d.batch["response_mask"]                                                  # 첫 토큰만(전부 잘린 미니배치 0/0 방지)
    assert m[0, 1:].sum() == 0 and m[0, 0] == 1 and m[1:].sum() > 0
    assert int(d.batch["attention_mask"][0].sum()) == PLEN + len(cases[0][2])     # 사본에 썼다 — attention_mask 불변
    assert str(d.non_tensor_batch["uid"][0]).endswith("#cut0") and tel["pfx_informative_n"] == 1.0

def test_pfx_rep_penalizes_only_after_third_same_box_even_on_cut_rows(pfx_env, monkeypatch):
    """수정 43 PFX_REP: 같은 답 3번째 박스 뒤 토큰에만 −c(끝낸 행 · 잘린 행 모두) · 그 앞(되짚기·고치는 계산)은 결과 adv 그대로 · mask 로 빠진 잘린 행은 결과 adv 0 이지만 반복 구간은 손실에 남아 벌만 받는다 · 총량 ≤ REP_CAP 몫."""
    rep3 = r" \boxed{7} a \boxed{7} b \boxed{7}"
    cases = [(r"x \boxed{3}", "7", FILL + rep3 + " tail tail tail."),     # 고친 뒤 반복 확인(성공) → 꼬리만 벌
             (r"x \boxed{3}", "7", FILL + rep3 + FILL + FILL),            # 반복하다 잘림(가장 긴 행) → 빠지지만 꼬리 벌
             (r"x \boxed{3}", "7", FILL + r" \boxed{9}")]                # 실패, 반복 없음 → 크레딧 없음
    _opsd_batch(monkeypatch, cases, ["g0"] * 3)
    base, _ = _pfx_run(monkeypatch, PFX_TRUNC="mask")
    adv, (_, cr, tel) = _pfx_run(monkeypatch, PFX_TRUNC="mask", PFX_REP="0.5")
    j0 = [H.loop_char(c) for *_, c in cases]
    assert j0[2] is None and sorted(cr) == [0, 1] and cr[0][0] == j0[0] and cr[1][0] == j0[1]
    assert tel["pfx_drop"] == [1] and tel["pfx_keep_from"] == {1: j0[1]} and tel["credit_cap"] == H.REP_CAP
    assert torch.allclose(adv[0, :j0[0]], base[0, :j0[0]]) and (adv[0, j0[0]:len(cases[0][2])] < base[0, j0[0]:len(cases[0][2])]).all()
    assert adv[1, :j0[1]].abs().sum() == 0 and (adv[1, j0[1]:] < 0).all()        # 빠진 잘린 행: 반복 구간만 벌
    m = _LAST["d"].batch["response_mask"]
    assert m[1, 1:j0[1]].sum() == 0 and m[1, j0[1]:].all() and torch.allclose(adv[2], base[2])
    assert tel["mass_share"] <= H.REP_CAP + 1e-6
    t = r"\boxed{7} a \boxed{7} b \boxed{7} c"                                       # loop_char = 같은 답(동치) 3번째 박스 끝
    assert H.loop_char(t) == t.index(" c") and H.loop_char(r"\boxed{1/2} \boxed{0.5} \boxed{\frac{1}{2}}") is not None
    assert H.loop_char(r"\boxed{7} \boxed{7} \boxed{4} \boxed{7}") is None and H.loop_char("no box") is None

def _teacher_fake(log):
    """선생님 대역: 트리 응답 u 번째 말 lp = −1 + .01u · topk 면 (ids 10u + k, log p −k − .01u); 머리·읽은 응답 글을 log 에."""
    def f(tr, trees, per_token=False, topk=0):
        log.extend((_heads_str(h), "".join(chr(c) for c in bl[0][1][1:])) for h, bl in trees)
        return [(torch.arange(bl[0][2])[:, None] * 10 + torch.arange(topk), -torch.arange(topk)[None] - torch.arange(bl[0][2])[:, None] / 100.0) if topk
                else [-1.0 + 0.01 * u for u in range(bl[0][2])] for _, bl in trees]
    return f

def test_pfx_opsd_original_blind_teacher_window_no_sampled_credit(pfx_env, monkeypatch):
    """수정 93 메인(B0 + PFX_OPSD_K): 눈 가린 선생님(문제 + FACT, 풀이 없음) · 틀린 첫 답 행 · 창 [16, 반복 시작) 은 PFX_DISTILL 과 같고, c_t 가산 대신 opsd_ids/lp/mask 를 싣는다 — 결과 adv 는 그대로 · 선생님 말 u ↔ 응답 말 u · 창 밖은 0."""
    cases = CASES_DS
    _opsd_batch(monkeypatch, cases, UIDS3)
    base, _ = _pfx_run(monkeypatch)
    from mc import trainer as T
    log = []
    monkeypatch.setattr(T, "ref_tree_score", _teacher_fake(log))
    adv, (_, _, tel) = _pfx_run(monkeypatch, PFX_DISTILL="0.25", PFX_OPSD_K="4")
    d = _LAST["d"].batch
    assert "ds_credit" not in tel and torch.equal(adv, base) and tel["ds_rows"] == 3.0                  # 표집 말 크레딧 없음 · 결과 GRPO 그대로
    assert len(log) == 3 and all("previous attempt at this problem answered 3" in h and "x \\boxed" not in h and len(r) == len(c[2]) for (h, r), c in zip(log, (cases[0], cases[1], cases[5])))
    m, j1 = d["opsd_mask"], H.loop_char(cases[1][2])
    assert d["opsd_ids"].shape == (6, d["responses"].shape[1], 4) and d["opsd_ids"].dtype == torch.int32 and d["opsd_lp"].dtype == torch.float16
    assert m.sum(1).tolist() == [len(cases[0][2]) - H.DS_FRONT, j1 - H.DS_FRONT, 0, 0, 0, len(cases[5][2]) - H.DS_FRONT] and m[1, H.DS_FRONT - 1] == 0 and m[1, H.DS_FRONT] == 1 and m[1, j1] == 0
    u = H.DS_FRONT + 3
    assert d["opsd_ids"][0, u].tolist() == [10 * u + k for k in range(4)] and float(d["opsd_lp"][0, u, 2]) == pytest.approx(-2 - u / 100, abs=0.05)
    assert d["opsd_ids"][1, :H.DS_FRONT].abs().sum() == 0 and d["opsd_ids"][1, j1:].abs().sum() == 0 and d["opsd_lp"][2].abs().sum() == 0
    import functools, sys; tr0 = _tr   # 11-16 PFX_OPSD_DECAY=4: step 3 → 창 값 0.5(창 자리는 그대로) · step 5 → 선생님 안 부르고 opsd_* 없음(결과 GRPO 만) · K 없이 켜면 즉사
    monkeypatch.setattr(sys.modules[__name__], "_tr", functools.partial(tr0, 3))
    _pfx_run(monkeypatch, PFX_DISTILL="0.25", PFX_OPSD_K="4", PFX_OPSD_DECAY="4")
    m2 = _LAST["d"].batch["opsd_mask"]
    assert torch.equal(m2, m * 0.5) and len(log) == 6
    monkeypatch.setattr(sys.modules[__name__], "_tr", functools.partial(tr0, 5))
    adv5, (_, _, tel5) = _pfx_run(monkeypatch, PFX_DISTILL="0.25", PFX_OPSD_K="4", PFX_OPSD_DECAY="4")
    assert "opsd_mask" not in _LAST["d"].batch.keys() and len(log) == 6 and torch.equal(adv5, base) and "ds_credit" not in tel5
    _pfx_run(monkeypatch, PFX_DISTILL="0.25", PFX_OPSD_K="4", PFX_OPSD_DECAY="4", PFX_MIX="1")   # PFX_MIX: λ=0 → teacher still off
    assert "opsd_mask" not in _LAST["d"].batch.keys() and len(log) == 6
    monkeypatch.setattr(sys.modules[__name__], "_tr", functools.partial(tr0, 3))
    _pfx_run(monkeypatch, PFX_DISTILL="0.25", PFX_OPSD_K="4", PFX_OPSD_DECAY="4", PFX_MIX="1")   # λ=.5 → kept rows weight 1 (not .5)
    assert torch.equal(_LAST["d"].batch["opsd_mask"], m) and len(log) == 9
    for bad in ({"PFX_MIX": "1", "PFX_OPSD_DECAY": "0"}, {"PFX_MIX": "2", "PFX_OPSD_DECAY": "4"}):
        with pytest.raises(ValueError, match="PFX_MIX"):
            _pfx_run(monkeypatch, PFX_DISTILL="0.25", PFX_OPSD_K="4", **bad)
    monkeypatch.delenv("PFX_MIX")
    with pytest.raises(ValueError, match="PFX_OPSD_DECAY"):
        _pfx_run(monkeypatch, PFX_DISTILL="0", PFX_OPSD_K="0", PFX_OPSD_DECAY="4")
    for k, v in (("PFX_OPSD_K", "-1"), ("PFX_DISTILL", "0"), ("PFX_OPSD_K", "0")):               # 창 선택용 DISTILL>0 필요 · 위약과 안 섞음 · K ≥ 0
        with pytest.raises(ValueError, match="PFX_OPSD_K"):
            _pfx_run(monkeypatch, **{"PFX_DISTILL": "0.25", "PFX_OPSD_K": "4", k: v})

def test_pfx_break_w_scales_only_right_first_failures(pfx_env, monkeypatch):
    """수정 43 PFX_BREAK_W: 맞은 첫 답을 뒤집어 실패한 행의 결과 adv 만 × w · 틀린 첫 답 행·성공 행은 그대로."""
    a1, _ = _pfx_run(monkeypatch)
    a2, (_, _, tel) = _pfx_run(monkeypatch, PFX_BREAK_W="2")
    assert tel["pfx_break_rows"] == 1.0 and torch.allclose(a2[2], 2 * a1[2]) and float(a1[2, 0]) < 0   # CASES_U 2 = 깨짐
    assert torch.allclose(a2[[0, 1, 3, 4, 5]], a1[[0, 1, 3, 4, 5]])

def test_pfx_truncated_continuation_keep_rewards_and_zero_is_removed(pfx_env, monkeypatch):
    """keep: 상한에서 잘린 이어쓰기도 도중 박스로 채점(옛 동작) · zero = 10-22 GRPO 대조(잘린 행 보상 0, drop 아님) · drop 은 즉사."""
    cases = [(r"y \boxed{7}", "7", FILL + FILL),                          # 맞은 첫 답, 새 박스 없이 상한까지 = 잘림
             (r"y \boxed{7}", "7", " done.")]                          # 짧게 끝냄
    monkeypatch.setattr(sys.modules[__name__], "CASES_U", cases)
    _, (tlr_keep, _, tk) = _pfx_run(monkeypatch)
    assert tk["pfx_cut_rows"] == 1.0 and tk["pfx_cut_correct"] == 1.0 and max(tlr_keep[0]) == 1.0
    _, (tlr_z, _, tz) = _pfx_run(monkeypatch, PFX_TRUNC="zero")      # 잘렸지만 맞았을 행 → 보상 0 · 학습에 남음(drop 없음)
    assert tz["pfx_cut_correct"] == 1.0 and max(tlr_z[0]) == 0.0 and not tz.get("pfx_drop") and max(tlr_z[1]) == 1.0
    _, (tlr_n, _, _) = _pfx_run(monkeypatch, PFX_TRUNC="zero", PFX_TRUNC_R="-0.5"); assert min(tlr_n[0]) == -0.5 and max(tlr_n[1]) == 1.0   # 10-24 잘린 행 벌 · 나머지 그대로
    _, (_, _, tb) = _pfx_run(monkeypatch, PFX_TRUNC="zero", PFX_BREAK_W="2"); assert tb["pfx_break_rows"] == 0.0   # 11-10: 잘림은 망침 아님(×2 없음)
    with pytest.raises(ValueError):
        _pfx_run(monkeypatch, PFX_TRUNC="drop")

def test_plain_rows_no_teacher_and_prefix_cap(pfx_env, monkeypatch):
    """PFX_MIX plain rows (prefix "") = plain GRPO, no teacher · PFX_CAP=c: a prefix row with ≥ c tokens counts as cut (PFX_TRUNC rule), a plain row of the same length does not (it may use the full width) · PFX_CAP ≥ width is refused (no-op lever)."""
    cases = [("", "7", FILL + r" \boxed{7}"), ("", "7", r" so \boxed{4}"),             # plain: long right · short wrong
             (r"x \boxed{3}", "7", FILL + r" \boxed{7}"), (r"x \boxed{3}", "7", FILL + FILL)]   # prefix: long fix · cut at width
    _opsd_batch(monkeypatch, cases, ["g0", "g0", "g1", "g1"])
    from mc import trainer as T
    log = []
    monkeypatch.setattr(T, "ref_tree_score", _teacher_fake(log))
    env = {"PFX_TRUNC": "zero", "PFX_DISTILL": "0.25", "PFX_OPSD_K": "4", "PFX_TEACHER_CTX": "blind"}
    _, (tlr, _, tel) = _pfx_run(monkeypatch, **env)
    m = _LAST["d"].batch["opsd_mask"]
    assert len(log) == 2 and m[:2].sum() == 0 and m[2:].sum(1).min() > 0                 # teacher on prefix rows only
    assert tel["pfx_cut_rows"] == 1.0 and max(tlr[0]) == 1.0 and max(tlr[2]) == 1.0
    _, (tlr, _, tel) = _pfx_run(monkeypatch, PFX_CAP="300", **env)
    assert tel["pfx_cut_rows"] == 2.0 and max(tlr[0]) == 1.0 and max(tlr[2]) == 0.0      # same length: plain row kept, prefix row cut
    with pytest.raises(ValueError, match="PFX_CAP"):
        _pfx_run(monkeypatch, PFX_CAP=str(len(cases[3][2])), **env)

def test_agent_loop_caps_prefix_rows_only(monkeypatch):
    """PFX_CAP: the agent loop passes max_tokens=cap for prefix rows only (vLLM server honours it); the shared dict is not changed."""
    pytest.importorskip("verl")
    from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop
    from mc import trainer as T
    seen = []
    async def fake(self, sp, **kw):
        seen.append(sp)
    monkeypatch.setattr(SingleTurnAgentLoop, "run", fake)
    monkeypatch.setenv("PFX_CAP", "300")
    agent, sp = T.prefix_agent_loop_cls().__new__(T.prefix_agent_loop_cls()), {"temperature": 1.0}
    for pre in ("x \\boxed{3}", ""):
        asyncio.run(agent.run(sp, extra_info={"prefix": pre}))
    assert seen == [{"temperature": 1.0, "max_tokens": 300}, {"temperature": 1.0}] and sp == {"temperature": 1.0}

class _ThinkTok(_Tok):   # "</think>" is ONE token (id 3), as in the Qwen3 tokenizer
    def decode(self, ids, skip_special_tokens=False):
        return super().decode(ids).replace("\x03", "</think>")
    def convert_tokens_to_ids(self, t):
        return {"</think>": 3}[t]

def test_thinking_teacher_and_repetition_stop_at_close_and_only_the_answer_is_graded(pfx_env, monkeypatch):
    """MC_THINK=1 (12-17): stored first attempt has no "<think>" · teacher window and repetition penalty end before </think> · reward = the answer after </think> (not closed = 0)."""
    from mc import trainer as T
    three = r" \boxed{3}" * 3
    cases = [(r"x \boxed{3}", "7", FILL + r" \boxed{7}" + "\x03 so " + r"\boxed{7}"), (r"x \boxed{3}", "7", FILL + r" \boxed{7}"),
             (r"y \boxed{7}", "7", FILL + r" \boxed{7}" + "\x03 so " + r"\boxed{4}"), (r"y \boxed{7}", "7", FILL + three + " z\x03 so " + r"\boxed{7}")]
    log = []
    monkeypatch.setenv("MC_THINK", "1"); monkeypatch.setattr(sys.modules[__name__], "_Tok", _ThinkTok)   # noqa: E702
    _opsd_batch(monkeypatch, cases, ["a", "a", "b", "b"]); monkeypatch.setattr(T, "ref_tree_score", _teacher_fake(log))   # noqa: E702
    _, (_, credit, tel) = _pfx_run(monkeypatch, LABEL="gold", PFX_DISTILL="0.5", PFX_OPSD_K="4", PFX_TEACHER_CTX="blind", PFX_REP="0.25")
    assert tel["r_last_all"] == [1.0, 0.0, 0.0, 1.0] and tel["pfx_fix_rows"] == 1 and tel["pfx_break_right"] == 0.5
    assert all(h.endswith("<think>\n") and "boxed{3}" not in h for h, _ in log) and len(log) == 4
    m, ends = _LAST["d"].batch["opsd_mask"], [c[2].find("\x03") for c in cases]
    assert [int(x.nonzero().max()) + 1 for x in m] == [e if e > 0 else len(c[2]) for e, c in zip(ends, cases)]
    assert list(credit) == [3] and credit[3][0] + len(credit[3][1]) == ends[3]

def test_first_answer_without_a_box_comes_from_the_row(pfx_env, monkeypatch):
    """--cut said (12-17): the first attempt ends at "answer is 7", no box -> right / wrong first answer is read from the stored first_answer."""
    real = _PfxBatch.__init__
    def init(self, cases=CASES):
        real(self, cases)
        for e, f in zip(self.non_tensor_batch["extra_info"], "3377"):
            e["first_answer"] = f
    monkeypatch.setattr(_PfxBatch, "__init__", init); monkeypatch.setattr(sys.modules[__name__], "CASES_U", [("so the answer is 3", "7", FILL + r" \boxed{7}"), ("so the answer is 3", "7", FILL), ("so the answer is 7", "7", FILL + r" \boxed{4}"), ("so the answer is 7", "7", FILL + r" \boxed{7}")])   # noqa: E702
    _, (_, _, tel) = _pfx_run(monkeypatch)
    assert tel["pfx_wrong_rows"] == 2 and tel["pfx_right_rows"] == 2 and tel["pfx_fix_rows"] == 1 and tel["pfx_break_right"] == 0.5
