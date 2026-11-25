"""mc.train_hook — 손잡이 검증 · PFX 중단 규칙 · 미구현 항의 즉사."""
from __future__ import annotations

import os

import pytest
from test_trainer import run_sh

from mc import train_hook as H


def test_arm_specs_shape():
    # 0925: 유일한 팔은 SPONT_PFX — SPONT_SCORE/SPONT_V5/SPONT_PMI2 와 그보다 앞선 주입 2턴/H3/SHIFT 팔은
    # 전부 경로째 삭제됐다.
    assert set(H.MC_ARM_SPECS) == {"SPONT_PFX"}
    assert H.arm_spec("SPONT_PFX")["pfx"] is True
    with pytest.raises(ValueError):
        H.arm_spec("NOPE")


def test_label_outcome_and_deleted_knobs(monkeypatch):
    """LABEL=gold|majority · OUTCOME_MODE=group 전용 · 지운 손잡이는 즉사(옛 큐 명령이 조용히 다른 팔로 돌지 않게 — `pfx_rewards` 첫 줄)."""
    monkeypatch.setenv("LABEL", "majority")
    assert H.label_mode() == "majority" and H.outcome_mode() == "group"
    for k, v in (("LABEL", "nope"), ("OUTCOME_MODE", "segment")):
        monkeypatch.setenv(k, v)
        with pytest.raises(ValueError):
            H.label_mode() if k == "LABEL" else H.outcome_mode()
    monkeypatch.delenv("OUTCOME_MODE")
    assert {"PFX_REP_HARD", "PFX_ROUTE", "MC_DUMP_ADV", "PFX_DISTILL_START", "PFX_ADV_CAP", "PFX_TEACH_POOL"} <= set(H.DELETED_KNOBS)
    for k in (*H.DELETED_KNOBS, "PMI2_X"):
        monkeypatch.setenv(k, "1")
        with pytest.raises(ValueError, match="지운 손잡이"):
            H.outcome_mode()
        monkeypatch.delenv(k)


def test_write_aborted(tmp_path, monkeypatch):
    monkeypatch.setenv("MC_CKPT_DIR", str(tmp_path / "ck"))
    H.write_aborted("because")
    assert (tmp_path / "ck" / "ABORTED.txt").read_text().strip() == "because"


def test_run_sh_rejects_non_pfx_arms():
    """SPONT_PFX 가 아닌 어떤 이름도 런처에서 즉사해야 한다(옛 팔이 이름만 남아 도는 일을 막는다)."""
    for arm in ("H2A_SCORE", "H2B_PMI", "H3_DISTILL", "SPONT_PMI", "SPONT_DIR", "SPONT_DIR_ANCHOR",
                "SPONT_SCORE", "SPONT_V5", "SPONT_PMI2"):
        r = run_sh(dict(os.environ), "3", arm)
        assert r.returncode != 0 and "SPONT_PFX" in r.stderr, arm


def _dry_run(ckpt_dir):
    return run_sh(dict(os.environ, CKPT_DIR=str(ckpt_dir)), "3").stdout


def test_run_sh_train_done_marker_skips_training(tmp_path):
    """운용 사고 대비: 학습 50/50 이 끝난 뒤 병합·평가가 실패해도 재시도가 **학습을 다시
    띄우지 않아야** 한다(옛 run_math_arm.sh 가 GPU 를 30분 놀린 자리). 마커가 그 계약이다."""
    ck = tmp_path / "ck"
    out = _dry_run(ck)
    assert "학습을 돌리지 않는다" in out and "TRAIN_DONE 있음" not in out
    (ck).mkdir(parents=True, exist_ok=True)
    (ck / "TRAIN_DONE").write_text("2026-09-21T00:00:00Z\n")
    out2 = _dry_run(ck)
    assert "TRAIN_DONE 있음" in out2 and "학습을 건너뛰고 병합·평가만" in out2
    # 마커가 있어도 병합·평가 단계는 그대로 계획된다 · 사후 평가는 single 12,288 하나(2턴 경로 없음)
    assert "post-train = merge ->" in out2 and "mc.eval {single}" in out2
    assert "mc.eval {single}" in out and "twoturn" not in out and "k=8 seed=11" in out
    assert "merged_mc_SPONT_PFX_gold_s2_r4096_step<N>" in out


def test_pfx_mix_keep_and_rows(monkeypatch):
    """a227 PFX_MIX: n_keep = round(λN), same fraction per first_wrong class, seeded by (seed, step) · mix_rows blanks the rest."""
    from types import SimpleNamespace as NS
    import numpy as np
    from mc.trainer import col, mix_rows
    fw, _ = [True] * 12 + [False] * 20, monkeypatch.setenv("PFX_OPSD_DECAY", "2")
    assert (H.teacher_lam(1), H.teacher_lam(2), H.teacher_lam(3)) == (1.0, 0.5, 0.0)
    k = H.mix_keep(fw, 0.5, 3, 2)
    assert len(k) == 16 and sum(fw[i] for i in k) == 6 and k == H.mix_keep(fw, 0.5, 3, 2) != H.mix_keep(fw, 0.5, 3, 4)
    assert H.mix_keep(fw, 1.0, 3, 1) == set(range(32)) and H.mix_keep(fw, 0.0, 3, 3) == set()
    assert [len(k := H.mix_keep(fw, 0.3, 0, 5)), sum(fw[i] for i in k)] == [10, 4]   # 9.6 → 10 = 3.75 → 4 wrong + 6 right
    ei = np.array([{"prefix": f"p{i}", "first_wrong": i < 4} for i in range(8)], dtype=object)
    b, g = NS(non_tensor_batch={"extra_info": ei}), NS(non_tensor_batch={"extra_info": ei, "prefix": np.array([e["prefix"] for e in ei], dtype=object)})
    mix_rows(NS(global_steps=2, config=NS(data={"seed": 3})), b, g)   # flat prefix column follows extra_info (col() must not raise)
    pre = col(g.non_tensor_batch, "prefix")
    assert pre.count("") == 4 and pre[:4].count("") == 2 and col(b.non_tensor_batch, "prefix") == pre and ei[0]["prefix"] == "p0"
