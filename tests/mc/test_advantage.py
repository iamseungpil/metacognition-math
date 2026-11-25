"""어드밴티지 자리 — 구간 크레딧이 **시퀀스 합으로 뭉개지지 않고** 그 토큰에만 얹히는가.

★왜 이 테스트가 있는가(0921 판정): verl 기본 GRPO 는 `scores = token_level_rewards.sum(-1)`
→ uid 중심화 → **스칼라를 응답 전 토큰에 브로드캐스트** 한다. 그래서 토큰별 크레딧을
`token_level_rewards` 에 넣으면 합만 남고 구간 국소화가 사라진다 — 크레딧은 **중심화 뒤에** 그 자리에 직접 더한다.
"""
from __future__ import annotations

import pytest
import torch

from mc import train_hook as H
from mc import trainer as T

B, T_LEN, PLEN = 4, 40, 3


class _Data:
    """verl DataProto 대역 — 훅이 만지는 키만 갖는다."""

    def __init__(self, uids):
        self.batch = {
            "prompts": torch.zeros(B, PLEN, dtype=torch.long),
            "responses": torch.arange(1, B * T_LEN + 1, dtype=torch.long).reshape(B, T_LEN),
            "attention_mask": torch.ones(B, PLEN + T_LEN, dtype=torch.long),
        }
        # 행마다 유효 응답 길이를 다르게 둔다(오른쪽 패딩) — 마스크 밖 가산을 잡기 위해.
        self.lens = [T_LEN, T_LEN, 30, 20]
        for i, n in enumerate(self.lens):
            self.batch["attention_mask"][i, PLEN + n:] = 0
        self.non_tensor_batch = {"uid": list(uids)}

    def __len__(self):
        return B


def _mock_original(data, adv_estimator=None, gamma=1.0, lam=1.0, num_repeat=1,
                   norm_adv_by_std_in_grpo=True, config=None):
    """verl GRPO 의 본질만 재현: 시퀀스 합 → uid 중심화 → 응답 전 토큰 브로드캐스트."""
    tlr = data.batch["token_level_rewards"]
    am = data.batch["attention_mask"]
    mask = am[:, PLEN:].float()
    data.batch["response_mask"] = mask
    scores = (tlr * mask).sum(-1)
    uids = list(data.non_tensor_batch["uid"])
    out = torch.zeros_like(tlr)
    for u in set(uids):
        idx = [i for i, x in enumerate(uids) if x == u]
        mean = scores[idx].mean()
        for i in idx:
            out[i] = (scores[i] - mean)
    data.batch["advantages"] = out * mask
    data.batch["returns"] = data.batch["advantages"]        # verl GRPO 규약: 같은 텐서(alias) — clone 아님
    _MOCK_SCORES.clear()
    _MOCK_SCORES.extend([float(x) for x in scores])
    return data


_MOCK_SCORES: list[float] = []


@pytest.fixture
def patched(monkeypatch):
    """`patch_compute_advantage` 를 모의 original 위에 설치하고 그 결과 함수를 돌려준다."""
    import verl.trainer.ppo.ray_trainer as rt
    monkeypatch.setattr(rt, "compute_advantage", _mock_original, raising=False)
    monkeypatch.setattr(rt, "_mc_patched", False, raising=False)
    T.patch_compute_advantage()
    fn = rt.compute_advantage
    assert fn is not _mock_original
    return fn


def _install_rewards(monkeypatch, *, r, credit, tel=None):
    """`token_rewards` 를 합성 결과로 바꾼다 — 결과 보상 r(마지막 토큰) + 구간 크레딧.
    `tel` 은 **같은 객체**를 돌려준다(호출자가 mass_share 를 되읽는다)."""
    tel = tel if tel is not None else {}

    def fake(data, tok, trainer, step):
        am = data.batch["attention_mask"]
        tlr = [[0.0] * T_LEN for _ in range(B)]
        for i in range(B):
            last = int(am[i, PLEN:].sum()) - 1
            tlr[i][last] = float(r[i])
        return tlr, credit, tel

    monkeypatch.setattr(H, "token_rewards", fake)
    T.CTX["tokenizer"], T.CTX["trainer"] = object(), None


def _mock_data_with(fn, monkeypatch, credit, r):
    _install_rewards(monkeypatch, r=r, credit=credit)
    data = _Data(["u", "u", "u", "u"])
    return fn(data, adv_estimator="grpo", config=None)


def test_credit_lands_only_on_its_tokens_inside_mask_and_moves_returns(patched, monkeypatch):
    """결과가 같은 두 행은 구간 토큰에서만 크레딧만큼 다르고 구간 밖은 **정확히 같다** · 행 3 의 유효 길이 20 뒤 크레딧은
    버린다(패딩에 보상 금지) · GRPO 규약: returns 도 같은 자리에서 같이 움직인다(alias 인데 두 번 더하면 2배 — 0921 step-1 덤프 실측)."""
    j0, n = 5, 6
    data = _mock_data_with(patched, monkeypatch, {1: (j0, [0.5] * n), 3: (18, [1.0] * 6)}, r=[1.0, 1.0, 1.0, 1.0])
    a = data.batch["advantages"]
    diff = a[1] - a[0]
    assert torch.allclose(diff[j0:j0 + n], torch.full((n,), 0.5)), diff[j0:j0 + n]
    off = torch.cat([diff[:j0], diff[j0 + n:]])
    assert torch.allclose(off, torch.zeros_like(off)), off
    assert torch.allclose(a[3, 18:20], torch.tensor([1.0, 1.0])) and torch.allclose(a[3, 20:], torch.zeros(T_LEN - 20))
    assert torch.allclose(data.batch["returns"], a) and data.batch["returns"].data_ptr() == a.data_ptr()


def test_credit_not_included_in_centering(patched, monkeypatch):
    """중심화에 들어가는 scores 는 **결과 보상만**이어야 한다(크레딧이 섞이면 형제 평균이
    크레딧으로 움직여 «구간이 있는 행이 이득»이 되는 가짜 신호가 생긴다)."""
    credit = {0: (2, [10.0] * 4)}
    _mock_data_with(patched, monkeypatch, credit, r=[1.0, 0.0, 0.0, 0.0])
    assert _MOCK_SCORES == [1.0, 0.0, 0.0, 0.0]


def test_mass_share_matches_hand_calc(patched, monkeypatch):
    """mass_share = Σ|크레딧| / (Σ|크레딧| + Σ_{response_mask}|결과 어드밴티지|)."""
    tel: dict = {}
    credit = {0: (2, [1.0, 1.0])}          # Σ|크레딧| = 2.0
    _install_rewards(monkeypatch, r=[1.0, 0.0, 0.0, 0.0], credit=credit, tel=tel)
    data = _Data(["u"] * 4)
    patched(data, adv_estimator="grpo", config=None)
    # 결과 어드밴티지: scores [1,0,0,0], 평균 .25 → [.75,-.25,-.25,-.25], 각 행 유효 토큰 전체
    outcome = 0.75 * 40 + 0.25 * 40 + 0.25 * 30 + 0.25 * 20
    assert tel["mass_share"] == pytest.approx(2.0 / (2.0 + outcome))

