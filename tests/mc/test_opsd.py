"""수정 93 OPSD 손실(`mc.ref_worker`) — 장난감 로짓으로 직접 계산과 대조(CPU)."""
import math
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

pytest.importorskip("verl")
from mc import ref_worker as R  # noqa: E402

PL, RL, P, T, V, K = [3, 2], [4, 5], 4, 6, 11, 3        # 행별 프롬프트·응답 길이 · 왼쪽 패딩 폭 · 응답 폭
WIN = {0: range(1, 3), 1: range(2, 5)}                    # 행 → 창 말


def _toy(seed=0):
    g = torch.Generator().manual_seed(seed)
    am = torch.zeros(2, P + T, dtype=torch.long)
    for s in range(2):
        am[s, P - PL[s]:P], am[s, P:P + RL[s]] = 1, 1
    m, ids, lp = torch.zeros(2, T), torch.zeros(2, T, K, dtype=torch.int32), torch.zeros(2, T, K, dtype=torch.float16)
    for s, ts in WIN.items():
        for t in ts:
            m[s, t], ids[s, t], lp[s, t] = 1, torch.randperm(V, generator=g)[:K].int(), torch.randn(K, generator=g).log_softmax(-1).half()
    lg = torch.randn(1, sum(PL) + sum(RL), V, generator=g).requires_grad_()
    return lg, {"attention_mask": am, "prompts": torch.zeros(2, P), "opsd_mask": m, "opsd_ids": ids, "opsd_lp": lp}


def _td(d, **flags):
    """`_toy` 배치 → 진짜 verl no-padding TensorDict(엔진 입력) + 손실 설정(token-mean · 분모 = 미니배치 응답 말 수)."""
    import verl.utils.tensordict_utils as tu
    from tensordict import TensorDict
    from verl.workers.utils.padding import left_right_2_no_padding
    am, b = d["attention_mask"], len(d["attention_mask"])
    td = left_right_2_no_padding(TensorDict({"input_ids": torch.randint(1, V, (b, P + T)), "attention_mask": am, "response_mask": am[:, P:].clone(), "position_ids": (am.cumsum(1) - 1).clamp(min=0),
                                             "prompts": torch.zeros(b, P, dtype=torch.long), "responses": torch.zeros(b, T, dtype=torch.long), "temperature": torch.ones(b),
                                             **{k: v for k, v in d.items() if k.startswith(("opsd", "rlsd", "adv"))}}, batch_size=[b]))
    tu.assign_non_tensor(td, distillation_use_topk=True, use_remove_padding=False, max_response_len=T, **flags)
    return td, NS(loss_agg_mode="token-mean", global_batch_info={"dp_size": 1, "batch_num_tokens": int(am[:, P:].sum()), "global_batch_size": None, "loss_scale_factor": None})


def _direct(lg, d):
    """정의대로: 줄 = 행 시작 + 프롬프트 − 1 + t, KL = Σ p̂_T (log p̂_T − log p_S[ids])."""
    out, off = torch.zeros(lg.shape[1]), [0, PL[0] + RL[0]]
    for s, ts in WIN.items():
        for t in ts:
            r, tl = off[s] + PL[s] - 1 + t, d["opsd_lp"][s, t].float()
            out = out.index_put((torch.tensor([r]),), (tl.softmax(-1) * (tl.log_softmax(-1) - lg[0, r].log_softmax(-1)[d["opsd_ids"][s, t].long()])).sum()[None])
    return out


def test_opsd_kl_matches_definition_alignment_and_student_only_gradient():
    lg, d = _toy()
    got = R.opsd_kl_rows(lg, d)["opsd_kl"][0]
    lg2 = lg.detach().clone().requires_grad_()
    want = _direct(lg2, d)
    assert torch.allclose(got, want, atol=1e-5) and (got != 0).sum() == 5 and (got > 0).sum() == 5      # 창 밖 줄은 0 · KL ≥ 0
    got.sum().backward(), want.sum().backward()
    assert torch.allclose(lg.grad, lg2.grad, atol=1e-5)
    rows = [PL[0] - 1 + t for t in WIN[0]] + [PL[0] + RL[0] + PL[1] - 1 + t for t in WIN[1]]
    assert (lg.grad.abs().sum(-1)[0] > 0).nonzero().flatten().tolist() == rows                           # 기울기는 창 줄의 학생 로짓에만


def test_opsd_loss_through_real_verl_engine_outputs_and_off_is_ppo_loss(monkeypatch):
    """진짜 verl 부품(`left_right_2_no_padding` → 엔진 `prepare_model_outputs` 로짓 처리기 → `no_padding_2_padding`·`agg_loss`): λ·Σ_창 KL/(응답 말 수) ·
    기울기는 창 줄의 학생 로짓에만 · opsd_* 없으면 ppo_loss 그대로 · 처리기가 안 불리면 조용히 건너뛰지 않는다."""
    import functools
    import verl.workers.utils.losses as L
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead as E
    monkeypatch.setattr(L, "ppo_loss", lambda c, mo, d, dp: (torch.tensor(0.0), {"a": 1}))
    monkeypatch.setenv("PFX_OPSD_COEF", "1.5")
    lg, d = _toy(1)
    td, cfg = _td(d)
    n0 = PL[0] + RL[0]
    pad = torch.zeros(2, n0, V)                                                                       # 행마다 오른쪽 패딩된 로짓(행 0 이 더 길다)
    pad[0], pad[1, :PL[1] + RL[1]] = lg[0, :n0].detach(), lg[0, n0:].detach()
    pad.requires_grad_()
    mo = E.prepare_model_outputs(NS(engine_config=NS(entropy_checkpointing=False)), NS(logits=pad), {"input_ids_rmpad_rolled": torch.roll(td["input_ids"].values(), -1, 0), "temperature": torch.ones(2)},
                                 td, functools.partial(R.opsd_loss, cfg))
    want = _direct(lg.detach(), d)
    loss, mt = R.opsd_loss(cfg, mo, td)
    assert float(loss) == pytest.approx(1.5 * float(want.sum()) / sum(RL), rel=1e-5) and mt["opsd/tok"].aggregate() == 5 and float(mt["opsd/kl_sum"].aggregate()) == pytest.approx(float(want.sum()), rel=1e-5)
    loss.backward()
    assert (pad.grad.abs().sum(-1) > 0).sum() == 5                                                    # 창 말 5개의 줄만
    td["opsd_mask"] = td["opsd_mask"] * 0.5                                                           # 11-16 감쇠: 창 값 = 스텝 계수 → 손실만 ×0.5, 계기(kl_sum·tok)는 그대로
    l2, m2 = R.opsd_loss(cfg, mo, td)
    assert float(l2) == pytest.approx(0.5 * float(loss), rel=1e-5) and m2["opsd/tok"].aggregate() == 5 and float(m2["opsd/kl_sum"].aggregate()) == pytest.approx(float(want.sum()), rel=1e-5)
    assert R.opsd_loss(cfg, {}, td.exclude("opsd_mask")) == (pytest.approx(0.0), {"a": 1})              # 끔 = ppo_loss 그대로
    with pytest.raises(AssertionError):
        R.opsd_loss(cfg, {}, td)


def test_patch_opsd_installs_loss_and_topk_flag(monkeypatch):
    import verl.utils.tensordict_utils as tu
    import verl.workers.engine_workers as ew
    from tensordict import TensorDict
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead as E
    seen = []
    monkeypatch.setattr(E, "forward_step", lambda self, mb, lf, fo: seen.append(tu.get_non_tensor_data(data=mb, key="distillation_use_topk", default=False)))
    monkeypatch.setattr(ew, "ppo_loss", ew.ppo_loss)
    monkeypatch.setenv("VERL_DISABLE_FLASH_ATTN_CE", "1")
    R.patch_opsd()
    assert ew.ppo_loss is R.opsd_loss
    for keys, fo in (({"opsd_mask": torch.zeros(1, 2)}, False), ({"opsd_mask": torch.zeros(1, 2)}, True), ({"x": torch.zeros(1, 2)}, False)):
        E.forward_step(None, TensorDict(keys, batch_size=[1]), None, fo)
    assert seen == [True, False, False]                                                                  # 학습 마이크로배치 + opsd_* 일 때만


def test_rlsd_adv_values_clip_sign_eps_and_zero_weight(monkeypatch):
    """a223 `rlsd_adv`: Â = A·((1−m) + m·clip(exp(sign(A)·(lp_T − lp_S)), 1−ε, 1+ε)) · ε = PFX_RLSD_EPS (default .2) · m = 0 → GRPO adv · no overflow."""
    a, lt = torch.tensor([[1.0, 1.0, -1.0, -1.0, 2.0, 0.0]]), torch.tensor([[-1.0, -1.0, -1.0, -1.0, -1.0, -1.0]])
    ls, m = torch.tensor([[-1.1, -9.0, -1.1, -1e30, -1.0, -5.0]]), torch.full((1, 6), 0.5)
    for eps in (None, "0.5"):
        monkeypatch.setenv("PFX_RLSD_EPS", eps) if eps else monkeypatch.delenv("PFX_RLSD_EPS", raising=False)
        e = float(eps or 0.2)
        w = torch.tensor([[math.exp(0.1), 1 + e, math.exp(-0.1), 1 - e, 1.0, 1.0]])                            # sign(A) flips the ratio · clip at 1±ε · A=0 → 1
        out, st = R.rlsd_adv(a, ls, lt, m)
        assert torch.allclose(out, a * (0.5 + 0.5 * w)) and st["rlsd/high"].aggregate() == 1 and st["rlsd/low"].aggregate() == 1
        assert float(st["rlsd/wc_max"].aggregate()) == pytest.approx(1 + e) and float(st["rlsd/wc_min"].aggregate()) == pytest.approx(1 - e) and torch.isfinite(out).all()
    assert torch.equal(R.rlsd_adv(a, ls, lt, torch.zeros(1, 6))[0], a)


def test_rlsd_reweights_adv_with_current_student_logp_per_micro_batch(monkeypatch):
    """opsd_loss with `rlsd_mask`: ppo_loss gets the reweighted adv from the current (detached) student log p · batch adv unchanged · `rlsd_line` · no mask → ppo_loss as is."""
    import verl.workers.utils.losses as L
    from verl.workers.utils.padding import no_padding_2_padding

    from mc.trainer import rlsd_line
    seen = []
    monkeypatch.setattr(L, "ppo_loss", lambda c, mo, d, dp: (seen.append(d["advantages"].clone()), (torch.tensor(0.0), {}))[1])
    _, d = _toy()
    a0, m = torch.tensor([[1.0] * T, [-2.0] * T]), d["opsd_mask"] * 0.5
    td, cfg = _td({"attention_mask": d["attention_mask"], "advantages": a0, "rlsd_mask": m, "rlsd_lp": torch.full((2, T), -1.0)})
    lpf = -torch.linspace(0.0, 2.0, int(d["attention_mask"].sum())).requires_grad_()
    _, mt = R.opsd_loss(cfg, {"log_probs": lpf}, td)
    wc = torch.exp(torch.sign(a0) * (-1.0 - no_padding_2_padding(lpf, td).detach())).clamp(0.8, 1.2)
    assert torch.allclose(seen[0], a0 * (1 - m + m * wc)) and not seen[0].requires_grad and torch.equal(td["advantages"], a0) and torch.equal(seen[0][m == 0], a0[m == 0])
    n = int((m > 0).sum())
    assert f"lam=0.5000 tokens={n} wclip_mean={float(wc[m > 0].mean()):.4f}" in rlsd_line(1, {"actor/" + k: v for k, v in mt.items()})
    R.opsd_loss(cfg, {"log_probs": lpf}, td.exclude("rlsd_mask"))
    assert torch.equal(seen[1], a0)


def test_forward_kl_keeps_mass_outside_top_k():
    """forward KL at student = teacher: p̂_T is renormalised over the top K, so the mass outside it remains."""
    tl = torch.randn(1, 50).log_softmax(-1)[:, :K]                       # 학생 = 선생님(같은 전체 분포) → 0
    assert float(R.opsd_kl(tl, tl.clone())) == pytest.approx(float(-tl.logsumexp(-1)), rel=1e-5)   # 정방향(원판): p̂_T 재정규화라 상위 K 밖 질량만큼 남는다


def test_lean_logits_same_values_and_grads_as_verl_one_row(monkeypatch):
    """11-07 MC_LEAN_LOGITS: 한 행 bf16 마이크로배치에서 log_probs·opsd_kl·entropy 와 로짓 기울기가 verl 원래 경로와 비트 단위로 같다(CH 2 로 쪼갬); 두 행이면 원래 함수."""
    import functools
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead as E
    monkeypatch.setattr(R.LeanLogp, "CH", 2)
    _, d = _toy(2)
    d, n = {k: v[1:] for k, v in d.items()}, PL[1] + RL[1]
    td, cfg = _td(d, calculate_entropy=True)
    args, outs = {"input_ids_rmpad_rolled": torch.roll(td["input_ids"].values(), -1, 0), "temperature": torch.ones(1)}, []
    base = torch.randn(1, n, V).bfloat16()
    for f in (E.prepare_model_outputs, functools.partial(R.lean_outputs, orig=E.prepare_model_outputs)):
        lg = base.clone().requires_grad_()
        mo = f(NS(engine_config=NS(entropy_checkpointing=True)), NS(logits=lg), args, td, functools.partial(R.opsd_loss, cfg))
        (mo["log_probs"].values().float().sum() + 3 * mo["opsd_kl"].values().sum()).backward()
        outs.append([mo[k].values().detach() for k in ("log_probs", "opsd_kl", "entropy")] + [lg.grad])
    assert outs[1][0].dtype == torch.bfloat16 and all(torch.equal(a, b) for a, b in zip(*outs))
    called = []
    R.lean_outputs(None, NS(logits=torch.zeros(2, 3, V).bfloat16()), args, td, None, orig=lambda *a: called.append(1))
    assert called == [1]


def test_lean_entropy_same_values_and_float64_grad():
    """11-07 a184: _chunked_entropy with grad = LeanEntropy: values bitwise = verl chunked function; grad = float64 autograd (bf16 rounding)."""
    import verl.utils.torch_functional as vf
    monkey, z = R.LeanEntropy.CH, torch.randn(5, 7, 300).bfloat16()
    R.LeanEntropy.CH = 3
    x, g = z.clone().requires_grad_(), torch.randn(5, 7)
    h = R._chunked_entropy(x); (h * g).sum().backward(); R.LeanEntropy.CH = monkey
    assert torch.equal(h.detach(), vf.entropy_from_logits_with_chunking(z.reshape(-1, 300)).reshape(5, 7))
    with torch.no_grad():
        assert torch.equal(R._chunked_entropy(z), h.detach())
    z64 = z.double().requires_grad_(); lp = z64.log_softmax(-1); ((-(lp.exp() * lp).sum(-1)) * g.double()).sum().backward()
    assert torch.allclose(x.grad.double(), z64.grad, atol=2e-3, rtol=1e-2)


def test_opsd_gate_outcome_driver_actor_validation_lineage(monkeypatch, tmp_path):
    """12-08 PFX_OPSD_GATE=outcome: all-correct group → mask 0 · all-wrong → as is · mixed → token kept iff sign(r − mean)·(lp_T − lp_S) > 0 (actor, detached student lp) · [MC][GATE] line · misuse refused · lineage _gto."""
    import os
    import subprocess

    import verl.workers.utils.losses as L
    from verl.workers.utils.padding import no_padding_2_padding

    from mc import train_hook as H
    from mc.trainer import opsd_line
    _, d = _toy()
    m0, b = d["opsd_mask"].clone(), {"opsd_mask": d["opsd_mask"].repeat(3, 1)}   # rows 0,1 all correct · 2,3 all wrong · 4 (r=1) / 5 (r=0) mixed
    assert H.opsd_gate(NS(batch=b), [1.0, 1.0, 0.0, 0.0, 1.0, 0.0], [[0, 1], [2, 3], [4, 5]], {4: (1, 3, [-1.0] * 4), 5: (2, 5, [-1.0] * 5)}, RL * 3)["gate_n"] == (1, 1, 1)
    assert b["opsd_mask"][:2].sum() == 0 and torch.equal(b["opsd_mask"][2:], m0.repeat(2, 1)) and b["gate_sign"][:, 0].tolist() == [0, 0, 0, 0, 1, -1] and b["gate_lp"].ne(0).sum() == 5 == -b["gate_lp"].sum()
    monkeypatch.setattr(L, "ppo_loss", lambda c, mo, dd, dp: (torch.tensor(0.0), {}))
    td, cfg = _td(d)
    lpf = -torch.linspace(0.0, 2.0, int(d["attention_mask"].sum()))
    td["gate_sign"], td["gate_lp"] = torch.tensor([[1.0] * T, [-1.0] * T]), no_padding_2_padding(lpf, td) + 0.1 * (-1.0) ** torch.arange(T)   # teacher above the student at even t
    keep = (m0 > 0) & ((torch.arange(T) % 2 == 0) == torch.tensor([[True], [False]]))
    _, mt = R.opsd_loss(cfg, {"log_probs": lpf, "opsd_kl": torch.ones_like(lpf)}, td)
    assert 0 < int(keep.sum()) < int((m0 > 0).sum()) and mt["opsd/tok"].aggregate() == keep.sum() and mt["opsd/kl_sum"].aggregate() == keep.sum()
    assert "[MC][GATE] step=1 groups all_correct=1 all_wrong=2 mixed=3 kl_tokens_kept=4/5" in opsd_line(1, (2, 5, "blind", 2, 0, 1, 2, 3), {"actor/opsd/tok": 4.0, "actor/opsd/kl_sum": 1.0})
    ok = {"PFX_DISTILL": "0.5", "PFX_OPSD_K": "4", "PFX_TEACHER_CTX": "blind", "PFX_OPSD_GATE": "outcome"}
    for env in ({"PFX_OPSD_GATE": "x"}, {"PFX_TEACHER_CTX": ""}, {"PFX_RLSD": "kl"}, {"PFX_MIX": "1", "PFX_OPSD_DECAY": "20"}, {}):
        for k in ("PFX_RLSD", "PFX_MIX", "PFX_OPSD_DECAY"):
            monkeypatch.delenv(k, raising=False)
        [monkeypatch.setenv(k, v) for k, v in {**ok, **env}.items()]
        with pytest.raises(ValueError, match="PFX_OPSD_GATE") if env else __import__("contextlib").nullcontext():
            assert H.knobs()["gate"] == "outcome"
    env = {**os.environ, "PROMPT_VARIANT": "plain", "LR_SCHED": "constant", "LABEL": "gold", "TAG": "p1333sw", "CKPT_DIR": str(tmp_path)}
    out = subprocess.run(["bash", "mc/run.sh", "SPONT_PFX", "2", "20", "--dry-run"], cwd=Path(__file__).resolve().parents[2], env=env, capture_output=True, text=True).stdout
    assert "LINEAGE=mc_SPONT_PFX_gold_s2_r4096_ds0.5K4_tcblind_gto_p1333sw" in out
