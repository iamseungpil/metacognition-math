"""수정 98 PFX_TEACHER_CTX — OPSD 선생님이 학생이 쓴 문맥(doubt) / 문제만(blind) / 행별 route_blind 로 이어쓰기 전체를 읽는다 (CPU)."""
import sys

import pytest
import torch

from mc import train_hook as H
from mc import trainer as T
from test_pfx import FILL, _LAST, _Tok, _opsd_batch, _PfxBatch, _pfx_run, _teacher_fake, pfx_env  # noqa: F401

CASES = [(r"x \boxed{3}", "7", FILL + r" \boxed{7}"),     # 틀린 첫 답 → 고침
         (r"y \boxed{7}", "7", FILL + " done."),          # 맞은 첫 답 유지(예전 선택에선 빠진 행)
         (r"y \boxed{7}", "7", FILL + FILL),              # 맞은 첫 답 · 가장 긴 행 = 상한에서 잘림
         ("w \\boxed{3}\n$$\n", "7", "$$\n\nWait")]       # 열린 $$ 디스플레이를 학생이 닫고(k=4) 이어감
UIDS = ["g0", "g0", "g1", "g1"]
KS = [0, 0, 0, 4]     #: 행별 창 시작 k(마지막 행만 «$$\n\n» 뒤)

dl = lambda c: H.DOUBT.lstrip("\n") if c.endswith("\n\n") else H.DOUBT   # noqa: E731  — 학생이 이미 빈 줄을 썼으면 의심 줄 앞 빈 줄을 겹치지 않는다
def _run(monkeypatch, route=None, **env):
    _opsd_batch(monkeypatch, CASES, UIDS)
    if route is not None:
        init = _PfxBatch.__init__
        monkeypatch.setattr(_PfxBatch, "__init__", lambda self, cases=CASES: (init(self, cases), [e.update(route_blind=r) for e, r in zip(self.non_tensor_batch["extra_info"], route)])[0])
    monkeypatch.setattr(T, "ref_tree_score", _teacher_fake(log := []))
    adv, (_, _, tel) = _pfx_run(monkeypatch, **{"PFX_DISTILL": "0.5", "PFX_OPSD_K": "4", "PFX_TRUNC": "mask", **env})
    return log, _LAST["d"].batch, tel, adv


def test_tctx_k_boundary():
    e = lambda s: [ord(c) for c in s]       # noqa: E731
    assert [H.tctx_k(_Tok(), e(s)) for s in ("$$\n\nWait", "$ x $ ok", "plain text here", "$$")] == [4, 1, 0, 1] and H.tctx_k(_Tok(), e("$") + [1]) == 1 and H.tctx_k(_Tok(), e("$")) == 0   # \n\n 우선 · 없으면 $ · 없으면 0 · 끝 말(EOS) 하나는 남김


def test_doubt_teacher_context_ends_where_continuation_starts_and_covers_all_rows_whole_continuation(pfx_env, monkeypatch):
    log, d, tel, adv = _run(monkeypatch, PFX_TEACHER_CTX="doubt")
    assert len(log) == 4 and tel["pfx_drop"] == [2] and float(adv[2].abs().sum()) == 0.0         # 잘린 행도 KL 행 · GRPO 는 예전처럼 뺀다
    for (head, resp), (pre, _, cont), k in zip(log, CASES, KS):
        assert head + resp == "P:Q" + pre + cont[:k] + dl(cont[:k]) + cont[k:] and resp == cont[k:] and head.endswith(dl(cont[:k]))   # 학생이 닫은 디스플레이 → 의심 줄 → k 뒤를 읽음
    m = d["opsd_mask"]
    assert m.sum(1).tolist() == [len(c[2]) - k for c, k in zip(CASES, KS)] and m[:, 0].tolist() == [1, 1, 1, 0] and m[3, 4] == 1   # 창 [k, n): DS_FRONT 건너뜀·마지막 박스 자름 없음
    assert d["opsd_ids"][0, 0].tolist() == [0, 1, 2, 3] and d["opsd_ids"][3, 4].tolist() == [0, 1, 2, 3]    # 선생님 y[k:] 의 첫 말 ↔ 응답 말 k
    assert T.CTX["trainer"].mc_opsd == (4, sum(len(c[2]) - k for c, k in zip(CASES, KS)), "doubt", 0, 4)


def test_blind_route_and_routegold_contexts_per_row(pfx_env, monkeypatch):
    log, d, _, _ = _run(monkeypatch, PFX_TEACHER_CTX="blind")
    assert [h for h, _ in log] == ["P:Q"] * 4 and [r for _, r in log] == [c[2] for c in CASES] and T.CTX["trainer"].mc_opsd[2:] == ("blind", 4, 0)   # 문제만 · 쪽지 없음 · 처음부터 읽음
    assert d["opsd_mask"][3].nonzero().flatten().tolist() == [4, 5, 6, 7] and d["opsd_ids"][3, 4].tolist() == [40, 41, 42, 43]   # 창은 같은 k 에서 시작(닫는 말은 채점 안 함) · 선생님 말 4 ↔ 응답 말 4
    dh = lambda i: "P:Q" + CASES[i][0] + CASES[i][2][:KS[i]] + dl(CASES[i][2][:KS[i]])      # noqa: E731
    log, _, _, _ = _run(monkeypatch, route=[True, False, False, False], PFX_TEACHER_CTX="route")
    assert [h for h, _ in log] == ["P:Q", dh(1), dh(2), dh(3)] and T.CTX["trainer"].mc_opsd[2:] == ("route", 1, 3)   # 행의 route_blind 대로
    log, _, _, _ = _run(monkeypatch, PFX_TEACHER_CTX="routegold", PFX_BLIND_NOTE=" NOTE {G}")          # 라벨 기준: 행 0·3 은 틀린 첫 답(x 3, w 3), 행 1·2 는 맞은 첫 답
    assert [h for h, _ in log] == ["P:Q NOTE 7", dh(1), dh(2), "P:Q NOTE 7"] and T.CTX["trainer"].mc_opsd[2:] == ("routegold", 2, 2)

def test_unset_keeps_original_window_and_report_and_misuse_is_refused(pfx_env, monkeypatch):
    log, d, _, _ = _run(monkeypatch)
    assert len(log) == 1 and "previous attempt" in log[0][0] and d["opsd_mask"][0].sum() == len(CASES[0][2]) - H.DS_FRONT and len(T.CTX["trainer"].mc_opsd) == 2   # 원판: 틀린 첫 답 행 · [16, 끝) · 보고 줄 그대로
    with pytest.raises(RuntimeError, match="route_blind"):
        _run(monkeypatch, PFX_TEACHER_CTX="route")
    for env, why in (({"PFX_TEACHER_CTX": "x"}, "doubt|blind|route"), ({"PFX_TEACHER_CTX": "doubt", "PFX_OPSD_K": "0"}, "PFX_TEACHER_CTX"), ({"PFX_TEACHER_CTX": "doubt", "PFX_DISTILL": "0"}, "PFX_OPSD_K")):
        with pytest.raises(ValueError, match=why):
            _pfx_run(monkeypatch, **{"PFX_DISTILL": "0.5", "PFX_OPSD_K": "4", **env})
    with pytest.raises(ValueError, match="지운 손잡이"):
        _pfx_run(monkeypatch, PFX_DISTILL="0.5", PFX_OPSD_K="4", PFX_TEACH_POOL="/x")



def test_same_control_teacher_context_equals_student_context_and_shuffle_placebo_moves_positions(pfx_env, monkeypatch):
    log, d, _, _ = _run(monkeypatch, PFX_TEACHER_CTX="same")
    for (h, r), (pre, _, cont), k in zip(log, CASES, KS):
        assert h == "P:Q" + pre and r == cont and all(h + r[:j] == "P:Q" + pre + cont[:j] for j in range(k, len(cont)))   # 쪽지·의심 줄 없음 · 창 [k, n) 모든 자리에서 선생님 입력 = 학생 입력
    assert d["opsd_mask"][3].nonzero().flatten().tolist() == [4, 5, 6, 7] and d["opsd_ids"][3, 4].tolist() == [40, 41, 42, 43] and T.CTX["trainer"].mc_opsd[2:] == ("same", 0, 4)   # 선생님 말 4 ↔ 응답 말 4
    _, d0, _, _ = _run(monkeypatch, PFX_OPSD_SHUF="0")
    _, d1, _, _ = _run(monkeypatch, PFX_OPSD_SHUF="1")
    assert torch.equal(d0["opsd_mask"], d1["opsd_mask"]) and not torch.equal(d0["opsd_ids"], d1["opsd_ids"])
    for i in torch.nonzero(d0["opsd_mask"].sum(1)).flatten().tolist():            # 행마다: 창 안 (ids, logp) 쌍의 다발은 그대로 · 창 밖 0
        w = d0["opsd_mask"][i] > 0
        f = lambda d: sorted(zip(d["opsd_ids"][i][w].tolist(), d["opsd_lp"][i][w].tolist()))   # noqa: E731
        assert f(d0) == f(d1) and not d1["opsd_ids"][i][~w].any() and (w.sum() < 2 or not torch.equal(d0["opsd_ids"][i], d1["opsd_ids"][i]))
    with pytest.raises(ValueError, match="OPSD_SHUF"):
        _pfx_run(monkeypatch, PFX_DISTILL="0.5", PFX_OPSD_K="0", PFX_OPSD_SHUF="1")


def test_nocut_drops_truncated_rows_from_teacher_only_and_misuse_is_refused(pfx_env, monkeypatch):
    """11-06 PFX_OPSD_NOCUT=1: 상한에서 잘린 행(2)만 선생님 KL 창에서 빠지고 나머지 창은 그대로 · 문맥 모드 없이 켜거나 rev 를 K 없이 켜면 즉사."""
    log, d, tel, _ = _run(monkeypatch, PFX_TEACHER_CTX="blind", PFX_OPSD_NOCUT="1")
    assert len(log) == 3 and d["opsd_mask"][2].sum() == 0 and tel["opsd_cut_skipped"] == 1.0 and T.CTX["trainer"].mc_opsd[2:] == ("blind", 3, 0)
    _, d0, tel0, _ = _run(monkeypatch, PFX_TEACHER_CTX="blind", PFX_OPSD_NOCUT="0")
    assert tel0["opsd_cut_skipped"] == 0.0 and d0["opsd_mask"][2].sum() > 0
    for i in (0, 1, 3):
        assert d["opsd_mask"][i].tolist() == d0["opsd_mask"][i].tolist()
    monkeypatch.setattr(sys.modules[__name__], "UIDS", ["g0", "g1", "g1", "g0"])   # 두 묶음 모두 맞음·틀림 섞임 → adv ≠ 0
    _, _, tz1, az1 = _run(monkeypatch, PFX_TEACHER_CTX="blind", PFX_OPSD_NOCUT="1", PFX_TRUNC="zero", PFX_TRUNC_R="0")   # 발사기 설정(zero): 잘린 행도 GRPO 에 남는다
    _, _, tz0, az0 = _run(monkeypatch, PFX_TEACHER_CTX="blind", PFX_OPSD_NOCUT="0", PFX_TRUNC="zero", PFX_TRUNC_R="0")
    assert tz1["r_last_all"] == tz0["r_last_all"] and torch.equal(az1, az0) and float(az0[2].abs().sum()) > 0   # 보상·adv 는 NOCUT 과 무관 · 잘린 행 adv ≠ 0(zero 라 학습에 남음)
    monkeypatch.setattr(sys.modules[__name__], "UIDS", ["g0", "g0", "g1", "g1"])
    for env in ({"PFX_OPSD_NOCUT": "1", "PFX_TEACHER_CTX": ""}, {"PFX_OPSD_DIR": "rev", "PFX_OPSD_K": "0", "PFX_DISTILL": "0", "PFX_TEACHER_CTX": "", "PFX_OPSD_NOCUT": "0"}, {"PFX_OPSD_DIR": "bad", "PFX_TEACHER_CTX": "blind"}):
        with pytest.raises(ValueError, match="PFX_OPSD_DIR"):
            _pfx_run(monkeypatch, **{"PFX_DISTILL": "0.5", "PFX_OPSD_K": "4", **env})


def test_reverse_kl_ships_fp32_teacher_rest_mass_only_for_rev(pfx_env, monkeypatch):
    """rev: 드라이버가 창 자리마다 log(1 − Σ_K p_T) 를 fp32 `opsd_rest` 로 싣는다(창 밖 0) · fwd 는 배치가 예전 그대로(키 없음)."""
    _, d, _, _ = _run(monkeypatch, PFX_TEACHER_CTX="blind", PFX_OPSD_DIR="fwd")
    assert "opsd_rest" not in d.keys()
    fake = _teacher_fake                                                          # 상위 K 밖 질량이 있게(Σ p ≈ .21) 선생님 log p 를 −2 옮김
    monkeypatch.setattr(sys.modules[__name__], "_teacher_fake", lambda log: (lambda *a, **k: [(i, v - 2.0) if isinstance(v, torch.Tensor) else v for i, v in fake(log)(*a, **k)]))
    _, d, _, _ = _run(monkeypatch, PFX_TEACHER_CTX="blind", PFX_OPSD_DIR="rev")
    m, r, lp = d["opsd_mask"] > 0, d["opsd_rest"], d["opsd_lp"].float()
    assert r.dtype == torch.float32 and not r[~m].any()
    want = torch.log1p(-lp[m].logsumexp(-1).exp().clamp(max=1 - 1e-6))
    assert torch.allclose(r[m], want, atol=1e-2) and (r[m] > -1.0).all()        # fp16 lp 로 다시 계산한 값과 일치 · 바닥(log 1e-6)에 걸리지 않음
    _, d1, _, _ = _run(monkeypatch, PFX_TEACHER_CTX="blind", PFX_OPSD_DIR="rev", PFX_OPSD_SHUF="1")     # 위약과 함께여도 나머지 칸은 섞인 lp 와 짝
    m1, lp1 = d1["opsd_mask"] > 0, d1["opsd_lp"].float()
    assert torch.allclose(d1["opsd_rest"][m1], torch.log1p(-lp1[m1].logsumexp(-1).exp().clamp(max=1 - 1e-6)), atol=1e-2)


def test_rlsd_ships_blind_teacher_sampled_logp_and_lambda_window_without_kl(pfx_env, monkeypatch):
    """a223 PFX_RLSD=1(드라이버): 선생님은 표집 말 log p 만(상위 K·opsd_* 없음) · `rlsd_lp` = 응답 말 t 의 선생님 log p(−1 + .01t), 창 [k, n) 밖 0 ·
    `rlsd_mask` = 창 안 λ = .5 × 감쇠 · 결과 adv 는 드라이버에서 그대로(크기는 액터가 현재 log p 로) · 감쇠 끝이면 둘 다 없음 · 문맥 모드 없이/rev 와 켜면 즉사."""
    import functools
    _opsd_batch(monkeypatch, CASES, UIDS)
    base, _ = _pfx_run(monkeypatch, PFX_TRUNC="zero")
    log, d, tel, adv = _run(monkeypatch, PFX_TEACHER_CTX="blind", PFX_RLSD="1", PFX_TRUNC="zero")
    assert [h for h, _ in log] == ["P:Q"] * 4 and "opsd_mask" not in d.keys() and torch.equal(adv, base) and tel["rlsd_lam"] == 0.5
    for i, (k, (_, _, c)) in enumerate(zip(KS, CASES)):
        t = torch.arange(d["rlsd_lp"].shape[1])
        assert torch.allclose(d["rlsd_lp"][i], torch.where((t >= k) & (t < len(c)), -1.0 + 0.01 * t, torch.zeros(())), atol=1e-6) and torch.equal(d["rlsd_mask"][i], 0.5 * ((t >= k) & (t < len(c))).float())
    pf = sys.modules[_pfx_run.__module__]
    monkeypatch.setattr(pf, "_tr", functools.partial(pf._tr, 5))
    _, d5, _, adv5 = _run(monkeypatch, PFX_TEACHER_CTX="blind", PFX_RLSD="1", PFX_TRUNC="zero", PFX_OPSD_DECAY="4")
    assert torch.equal(adv5, base) and "rlsd_mask" not in d5.keys()
    for env in ({"PFX_TEACHER_CTX": ""}, {"PFX_OPSD_DIR": "rev"}):
        with pytest.raises(ValueError, match="PFX_RLSD"):
            _pfx_run(monkeypatch, **{"PFX_DISTILL": "0.5", "PFX_OPSD_K": "4", "PFX_TEACHER_CTX": "blind", "PFX_RLSD": "1", **env})
