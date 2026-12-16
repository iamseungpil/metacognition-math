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
def _run(monkeypatch, ei=None, **env):
    _opsd_batch(monkeypatch, CASES, UIDS)
    if ei is not None:      # 행별 extra_info 덧쓰기(route_blind · 문제 글)
        init = _PfxBatch.__init__
        monkeypatch.setattr(_PfxBatch, "__init__", lambda self, cases=CASES: (init(self, cases), [e.update(x) for e, x in zip(self.non_tensor_batch["extra_info"], ei)])[0])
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


def test_blind_and_route_contexts_per_row(pfx_env, monkeypatch):
    log, d, _, _ = _run(monkeypatch, PFX_TEACHER_CTX="blind")
    assert [h for h, _ in log] == ["P:Q"] * 4 and [r for _, r in log] == [c[2] for c in CASES] and T.CTX["trainer"].mc_opsd[2:] == ("blind", 4, 0)   # 문제만 · 쪽지 없음 · 처음부터 읽음
    assert d["opsd_mask"][3].nonzero().flatten().tolist() == [4, 5, 6, 7] and d["opsd_ids"][3, 4].tolist() == [40, 41, 42, 43]   # 창은 같은 k 에서 시작(닫는 말은 채점 안 함) · 선생님 말 4 ↔ 응답 말 4
    dh = lambda i: "P:Q" + CASES[i][0] + CASES[i][2][:KS[i]] + dl(CASES[i][2][:KS[i]])      # noqa: E731
    log, _, _, _ = _run(monkeypatch, ei=[{"route_blind": r} for r in (True, False, False, False)], PFX_TEACHER_CTX="route")
    assert [h for h, _ in log] == ["P:Q", dh(1), dh(2), dh(3)] and T.CTX["trainer"].mc_opsd[2:] == ("route", 1, 3)   # 행의 route_blind 대로


def test_placebo_other_problem(pfx_env, monkeypatch, capsys):
    """12-04 PFX_TEACHER_CTX=other: blind teacher reads the OTHER problem of the batch (q0 ↔ q1)"""
    log, _, _, _ = _run(monkeypatch, ei=[{"problem": f"Q{i // 2}"} for i in range(4)], PFX_TEACHER_CTX="other")
    assert [h for h, _ in log] == ["P:Q1", "P:Q1", "P:Q0", "P:Q0"] and "[MC][PLACEBO] step=1 rows=4 differ=1.000" in capsys.readouterr().out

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


def test_same_control_teacher_context_equals_student_context(pfx_env, monkeypatch):
    log, d, _, _ = _run(monkeypatch, PFX_TEACHER_CTX="same")
    for (h, r), (pre, _, cont), k in zip(log, CASES, KS):
        assert h == "P:Q" + pre and r == cont and all(h + r[:j] == "P:Q" + pre + cont[:j] for j in range(k, len(cont)))   # 쪽지·의심 줄 없음 · 창 [k, n) 모든 자리에서 선생님 입력 = 학생 입력
    assert d["opsd_mask"][3].nonzero().flatten().tolist() == [4, 5, 6, 7] and d["opsd_ids"][3, 4].tolist() == [40, 41, 42, 43] and T.CTX["trainer"].mc_opsd[2:] == ("same", 0, 4)   # 선생님 말 4 ↔ 응답 말 4
    with pytest.raises(ValueError, match="지운 손잡이"):   # 12-04: PFX_OPSD_SHUF placebo removed
        _pfx_run(monkeypatch, PFX_DISTILL="0.5", PFX_OPSD_K="4", PFX_OPSD_SHUF="1")

