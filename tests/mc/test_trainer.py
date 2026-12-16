"""mc.trainer — 접두 공유 트리 채점(= naive forward) · 워커 env 목록."""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pandas as pd
import pytest
import torch

from mc import trainer as T

ROOT = Path(__file__).resolve().parents[2]


def run_sh(env, steps="20", arm="SPONT_PFX"):
    """`mc/run.sh <arm> 2 <steps> --dry-run` (CompletedProcess) — 체크포인트·잡을 건드리지 않는다."""
    return subprocess.run(["bash", "mc/run.sh", arm, "2", steps, "--dry-run"], cwd=ROOT, env=env, capture_output=True, text=True)


class FakeTok:
    """글자 수 = 토큰 수 · chat 템플릿 = 내용 이어 붙이기(`check_prompt_lengths` 대조용)."""
    def encode(self, s, add_special_tokens=False):
        return [0] * len(s)

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
        return "".join(m["content"] for m in msgs)


def tiny_lm(vocab: int = 128, seed: int = 0):
    """CPU 작은 Qwen3(sdpa) — 트리 채점 대조용."""
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=1024,
                      attn_implementation="sdpa")
    return Qwen3ForCausalLM(cfg).eval()


def naive_score(model, ctx, tgt) -> float:
    """문맥+대상 한 시퀀스 forward — Σ log p(대상)."""
    with torch.no_grad():
        lp = torch.log_softmax(model(torch.as_tensor([list(ctx) + list(tgt)])).logits[0].float(), -1)
    return sum(lp[len(ctx) + j - 1, t].item() for j, t in enumerate(tgt))


def test_tree_score_equals_naive_per_sequence():
    """접두 공유 트리 forward 한 번 = 자리·후보마다 따로 넣은 naive forward(자리 3 × 후보 3, 대상 길이 제각각)."""
    m, g = tiny_lm(), torch.Generator().manual_seed(1)
    prefix = torch.randint(1, 128, (57,), generator=g).tolist()
    heads = [5, 6, 7]
    blocks = [(t, heads + tg, len(tg)) for t in (9, 30, 57) for tg in ([11], [12, 13, 14], [15, 16])]
    with torch.no_grad():
        got = T.tree_score(m, prefix, blocks)
    want = [naive_score(m, prefix[:t] + heads + b[:len(b) - n - len(heads)], b[len(b) - n:])
            for t, b, n in blocks]
    assert got == pytest.approx(want, abs=1e-4)


def test_tree_inputs_mask_and_padding():
    ids, pos, ok, keep, lab, own = T.tree_inputs([1, 2, 3, 4], [(2, [7, 8, 9], 2)], align=16)
    assert ids.shape[0] == 16 and ids[:7].tolist() == [1, 2, 3, 4, 7, 8, 9]
    assert pos[:7].tolist() == [0, 1, 2, 3, 2, 3, 4]                 # 블록 위치는 자리 t 부터
    assert ok[4].tolist()[:7] == [True, True, False, False, True, False, False]   # 접두[:2] + 자기
    assert not ok[6, 2:4].any() and ok[6, 4:7].all()                  # 접두[2:] 는 못 본다
    assert keep == [4, 5] and lab == [8, 9] and own == [0, 0]
    assert ok[7:, :7].sum() == 0 and ok[7:, 7:].equal(torch.eye(9, dtype=torch.bool))   # 채움은 자기만


def test_worker_env_keys_cover_every_live_knob_and_ray_env_carries_set_vars(monkeypatch):
    """Ray 워커는 드라이버 env 를 상속하지 않는다 — 손잡이를 빼먹으면 팔이 조용히 대조군이 된다(이 저장소에 두 번 있던 사고). SPONT_PFX 만 남은 뒤(0925)의 live 손잡이만 남는다."""
    for k in ("LABEL", "MC_CKPT_DIR", "PROMPT_VARIANT", "OUTCOME_MODE", "PFX_WEIGHT_KEY", "PFX_TRUNC",
              "PFX_FORK", "PFX_REP", "PFX_BREAK_W", "PFX_TEACHER_CTX", "PFX_OPSD_K", "PFX_OPSD_COEF", "PFX_OPSD_DECAY", "PFX_OPSD_SHUF"):
        assert k in T.WORKER_ENV_KEYS
    for k in ("W_PMI", "W_PMI2", "SCORE_ALPHA_POS", "SCORE_ALPHA_NEG", "DECISION_TOKENS", "ZONE_SCALE",
              "BETA_FIRST", "OPT_GRADE", "W_DISTILL", "T2_LEN", "PFX_CHECK_COST", "PFX_RIGHT_SHARE", "PFX_FIN", "PFX_OUTCOME", "MC_DUMP_ADV"):
        assert k not in T.WORKER_ENV_KEYS
    assert "PFX_WEIGHT_KEY" not in T._ray_env()          # 실린 키도 설정된 것만(미설정 ≠ 빈 문자열)
    monkeypatch.setenv("PFX_WEIGHT_KEY", "sample_weight")
    assert T._ray_env()["PFX_WEIGHT_KEY"] == "sample_weight"
    monkeypatch.delenv("MC_ZMQ_TAG", raising=False)                  # 0928: 잡마다 다른 vLLM 가중치 소켓 꼬리표
    assert T._ray_env()["MC_ZMQ_TAG"] == f"-mc{os.getpid()}"


def test_compute_reward_colocate_fallback_returns_rm_scores_shape():
    """실제 경로에서는 이 오버라이드가 호출되지 않는다(rm_scores 가 agent-loop 에서 먼저 채워진다) — 여기서는 zero-fallback 안전망 자체의 모양만 고정한다."""
    pytest.importorskip("verl")
    MCTrainer = T.build_trainer_cls()
    out = MCTrainer._compute_reward_colocate(object.__new__(MCTrainer), type("B", (), {"batch": {"responses": torch.zeros(3, 5, dtype=torch.long)}})())
    assert out.batch["rm_scores"].shape == (3, 5)


def test_ray_init_kwargs_pin_num_cpus_and_timeouts():
    """2026-09-21 사고: num_cpus 미지정 → Ray 가 124코어만큼 워커를 선기동 → sitecustomize 가 워커마다 NFS 에서 torch/verl 을 import → 116개가 등록 타임아웃(60s)에 걸려 죽고 main_task 가 영원히 스케줄되지 않았다. 세 겹의 방어를 코드로 고정한다(중단 rc 75 = 큐가 재시도 안 함)."""
    from types import SimpleNamespace as NS
    kw = T.ray_init_kwargs()
    assert kw["num_cpus"] == 16                       # 기본 agent.num_workers=8 + 여유
    assert T.ray_init_kwargs(NS(actor_rollout_ref=NS(rollout=NS(agent=NS(num_workers=32)))))["num_cpus"] == 40
    sc = kw["_system_config"]
    assert sc["worker_register_timeout_seconds"] == 600
    assert sc["agent_register_timeout_ms"] == 600000
    assert kw["include_dashboard"] is False and T.ABORT_EXIT_CODE == 75
    assert T.PRESTART_OFF == {"RAY_enable_worker_prestart": "0",
                              "RAY_prestart_worker_first_driver": "0"}
    txt = (ROOT / "mc" / "run.sh").read_text()
    assert "export RAY_enable_worker_prestart=0" in txt
    assert "export RAY_prestart_worker_first_driver=0" in txt


def test_run_sh_never_selects_bitsandbytes_even_with_slim_paged(tmp_path):
    """2026-09-21 연기시험 실패: 잡 cmd 의 `PAGED=1 SLIM=1` 이 옛 런처 관례대로 8비트 옵티마이저를 골라 `build_optimizer` 에서 `ImportError: bitsandbytes.optim` 으로 죽었다 (verl09 env 에 그 패키지가 없고 env 는 바꿀 수 없다). 손잡이를 없앴음을 고정한다."""
    env = dict(os.environ, SLIM="1", PAGED="1", CKPT_DIR=str(tmp_path / "ckpt"))   # 실제 체크포인트 자리에 mkdir 금지
    cmd = run_sh(env, "3").stdout.split("exact train command:")[1]
    assert "bitsandbytes" not in cmd and "8bit" not in cmd.lower()
    assert re.search(r"optim\.optimizer_impl=torch\.optim", cmd)
    assert re.search(r"optim\.optimizer=AdamW\b", cmd)
    # 8비트를 못 쓰므로 메모리는 이 오프로드가 맡는다 — 항상 켜져 있어야 한다.
    assert "actor.fsdp_config.optimizer_offload=true" in cmd


def test_check_prompt_lengths_dies_on_overlong(tmp_path, monkeypatch):
    """verl 은 `max_prompt_length` 를 넘는 행을 **조용히 버린다**(overlong 필터) — 학습 풀의 프롬프트가 max 1,891 · p99 1,079 인데 판을 1024 로 두면 가장 어려운 문제만 표본에서 사라진다(0921 측정 오류). 조용한 필터 대신 발사 자리에서 죽어야 한다."""
    from mc.context import SOLVE_MATH_OPT
    f = tmp_path / "train.parquet"
    probs = ["q", "qq", "q" * 5000]
    # 프롬프트는 parquet 의 `prompt` 컬럼에 구워져 있다 — check_prompt_lengths 가
    # PROMPT_VARIANT 와 대조한다(어긋나면 팔이 조용히 대조군이 된다).
    pr = [[{"role": "system", "content": SOLVE_MATH_OPT}, {"role": "user", "content": q}]
          for q in probs]
    pd.DataFrame({"problem": probs, "prompt": pr}).to_parquet(f, index=False)
    with pytest.raises(ValueError, match="조용히 버리.*MAX_PROMPT"):
        T.check_prompt_lengths(FakeTok(), str(f), 2048)
    # 충분히 넓으면 통과하고 통계를 돌려준다
    stat = T.check_prompt_lengths(FakeTok(), str(f), 99999)
    assert stat["n"] == 3 and stat["n_over"] == 0 and stat["max"] > 5000
    assert stat["p99"] >= stat["max"] or stat["p99"] > 0
    # 손잡이와 데이터가 어긋나면 fail-closed
    monkeypatch.setenv("PROMPT_VARIANT", "plain")
    with pytest.raises(ValueError, match="PROMPT_VARIANT=plain"):
        T.check_prompt_lengths(FakeTok(), str(f), 99999)


def test_fill_verl_defaults_fills_missing_rollout_keys():
    """verl 0.9 는 rollout.disaggregation 같은 키를 raw DictConfig 에서 직접 읽는데 우리 config 는 `defaults:` 없는 단독 yaml 이라 이 키들이 없다(ConfigAttributeError, LLMServerManager.__init__). fill_verl_defaults 가 verl 완전판 기본값으로 채우되 우리 값은 그대로 살아남아야 한다."""
    pytest.importorskip("verl")
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(ROOT / "configs" / "countdown_6arm.yaml")
    merged = T.fill_verl_defaults(cfg)
    assert merged.actor_rollout_ref.rollout.disaggregation.enabled is False   # verl 이 raw 로 읽는, 우리 yaml 에 없던 키
    # 우리 값은 병합 뒤에도 살아남아야 한다(interpolation 은 resolve 하지 않는다)
    assert merged.actor_rollout_ref.rollout.mode == "async"
    assert merged.actor_rollout_ref.rollout.name == "vllm"
    assert merged.algorithm.adv_estimator == cfg.algorithm.adv_estimator


def test_ref_worker_pickles_by_reference():
    """0924 사고: 함수 안에서 만든 워커 클래스는 cloudpickle 이 값으로 실어 verl 전역(transfer_queue)에서 즉사했다."""
    import ray
    from ray import cloudpickle
    from mc.ref_worker import MCRefWorker
    cloudpickle.dumps(ray.remote(MCRefWorker).__ray_metadata__.modified_class)
    assert "mc.ref_worker" in str(cloudpickle.dumps(MCRefWorker))[:200]      # 참조(모듈·이름)로 실린다


def test_no_gpu_visible_in_tests():
    assert not torch.cuda.is_available()                              # conftest 가 GPU 를 가린다


def test_tree_score_per_token_and_topk_and_opsd_report(monkeypatch, capsys):
    """수정 28: per_token 이면 블록마다 대상 토큰별 log p — 합 = 블록 점수, 길이 = 대상 수. 수정 93: topk 면 블록마다 (ids [m,K] int32, log p [m,K]) — 내림차순 · 질량 ≤ 1 · 표집 말이 상위에 있으면 per_token 값과 같다. 보고 줄 = 워커 계기의 비."""
    from types import SimpleNamespace as NS
    m, g = tiny_lm(), torch.Generator().manual_seed(3)
    prefix = torch.randint(1, 128, (40,), generator=g).tolist()
    blocks = [(39, [prefix[38]] + [11, 12, 13], 3), (20, [5, 6, 7, 8, 9], 4)]
    with torch.no_grad():
        tot, per, top = (T.tree_score(m, prefix, blocks, **kw) for kw in ({}, {"per_token": True}, {"per_token": True, "topk": 128}))
    assert [len(v) for v in per] == [3, 4] and [sum(v) for v in per] == pytest.approx(tot, abs=1e-6)
    for (ids, lp), p, (_, toks, n) in zip(top, per, blocks):
        assert ids.shape == lp.shape == (n, 128) and ids.dtype == torch.int32 and (lp[:, :-1] >= lp[:, 1:]).all() and (lp.exp().sum(-1) - 1).abs().max() < 1e-4
        got = lp.gather(1, (ids == torch.tensor(toks[-n:])[:, None]).int().argmax(1, keepdim=True))[:, 0]
        assert got.tolist() == pytest.approx(p, abs=1e-5)                       # K = 어휘 전체 → 표집 말 값이 그대로 들어 있다
    assert T.opsd_line(3, (2, 40), {"actor/opsd/kl_sum": [1.0, 3.0], "actor/opsd/tok": [20.0, 20.0]}) == "[MC][OPSD] step=3 rows=2 tokens=40 kl_mean=0.1000"
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer
    monkeypatch.setattr(RayPPOTrainer, "_update_actor", lambda self, b: NS(meta_info={"metrics": {}}))
    cls = T.build_trainer_cls()
    tr = cls.__new__(cls)
    tr.global_steps, tr.mc_opsd = 7, (1, 5)          # 훅은 `mc.trainer` 를 따로 import 하므로(진입점 __main__) 모듈 전역 CTX 가 아니라 trainer 속성으로 전한다
    tr._update_actor(None), tr._update_actor(None)
    assert capsys.readouterr().out.count("[MC][OPSD] step=7 rows=1 tokens=5") == 1       # 스텝당 한 줄(OPSD 가 없던 스텝엔 없음)
    mt = {"actor/opsd/kl_sum": [1.0, 3.0], "actor/opsd/tok": [20.0, 20.0]}
    assert T.opsd_line(3, (3, 40, "route", 2, 1), mt).splitlines()[1] == "[MC][TCTX] step=3 mode=route rows=3 blind_rows=2 doubt_rows=1 tokens=40 kl_mean=0.1000"   # 수정 98


def test_run_sh_pfx_lineage_suffixes(tmp_path):
    """resume 안전: 변형마다 계보(체크포인트 자리)가 다르다 · 지운 손잡이는 발사 전에 거부."""
    base = dict(os.environ, PROMPT_VARIANT="plain", LR_SCHED="constant", LABEL="gold", TAG="p1333sw",
                CKPT_DIR=str(tmp_path / "ckpt"))
    sh = lambda e: run_sh(e).stdout  # noqa: E731
    lineage = lambda **kw: re.search(r"LINEAGE=(\S+)", sh({**base, **kw})).group(1)  # noqa: E731
    assert lineage() == "mc_SPONT_PFX_gold_s2_r4096_p1333sw"
    assert lineage(MC_THINK="1") == "mc_SPONT_PFX_gold_s2_r4096_think_p1333sw" and "enable_thinking=true" in sh({**base, "MC_THINK": "1"})   # 11-06 생각 모드
    assert lineage(PFX_TRUNC="mask", PFX_BREAK_W="2", PFX_REP="0.25") == "mc_SPONT_PFX_gold_s2_r4096_tm_bw2_rp0.25_p1333sw"
    assert lineage(PFX_TRUNC="zero", PFX_BREAK_W="2", PFX_REP="0.25") == "mc_SPONT_PFX_gold_s2_r4096_t0_bw2_rp0.25_p1333sw"   # 10-22 GRPO 잘린 답 = 0 대조
    assert lineage(PFX_DISTILL="0.5", PFX_OPSD_K="32", PFX_OPSD_COEF="2", KL_COEF="0") == "mc_SPONT_PFX_gold_s2_r4096_ds0.5K32l2_kl0_p1333sw"   # 수정 93: 메인(원래 눈 가린 선생님 + 상위 K)
    assert lineage(PFX_DISTILL="0.5", PFX_OPSD_K="32") == "mc_SPONT_PFX_gold_s2_r4096_ds0.5K32_p1333sw" and lineage(PFX_DISTILL="0.5", PFX_OPSD_K="100", PFX_OPSD_DECAY="30") == "mc_SPONT_PFX_gold_s2_r4096_ds0.5K100dc30_p1333sw"
    assert lineage(PFX_DISTILL="0.5", PFX_OPSD_K="32", PFX_TEACHER_CTX="doubt", KL_COEF="0") == "mc_SPONT_PFX_gold_s2_r4096_ds0.5K32_tcdoubt_kl0_p1333sw"      # 수정 98
    assert lineage(PFX_DISTILL="0.5", PFX_OPSD_K="32", PFX_TEACHER_CTX="route") == "mc_SPONT_PFX_gold_s2_r4096_ds0.5K32_tcroute_p1333sw"
    assert lineage(PFX_DISTILL="0.5", PFX_OPSD_K="32", PFX_TEACHER_CTX="same") == "mc_SPONT_PFX_gold_s2_r4096_ds0.5K32_tcsame_p1333sw"   # 통제군 계보
    assert r"checkpoint.load_contents=\[model\]" in sh({**base, "CKPT_LOAD": "[model]"}) and "load_contents" not in sh(base)   # launcher: start from a kept model
    for k in ("PFX_ADV_CAP", "PFX_TEACH_POOL", "PFX_TEACHER"):
        bad = run_sh({**base, k: "4"})
        assert bad.returncode == 1 and "지운 손잡이" in bad.stderr                                                                             # 지운 손잡이(수정 48·91·92)는 발사 전에 거부
    assert lineage(PFX_TRUNC="mask", PFX_BREAK_W="2", PFX_REP="0.25", PFX_DISTILL="0.5", KL_COEF="0.05") == "mc_SPONT_PFX_gold_s2_r4096_tm_bw2_rp0.25_ds0.5_kl0.05_p1333sw"   # 확정 방법(65b)
    assert lineage(KL_COEF="0", CLIP_HIGH="0.28", MINI_BATCH="32") == "mc_SPONT_PFX_gold_s2_r4096_kl0_chi0.28_mb32_p1333sw"   # 수정 70
    assert "actor_rollout_ref.actor.kl_loss_coef=0.05" in sh({**base, "KL_COEF": "0.05"}) and "kl_loss_coef" not in sh(base)
    assert "++data.shuffle=False" in sh({**base, "DATA_SHUFFLE": "False"}) and "data.shuffle" not in sh(base)   # [A151] 순서대로 한 번


def test_mc_teacher_path_is_live_and_names_its_lineage(tmp_path, monkeypatch):
    """12-08: MC_TEACHER_PATH (frozen ref/teacher weights only) is accepted again, forwarded to Ray workers, tags the lineage `_tw<md5[:6]>`; unset = old name."""
    from mc import train_hook as H
    monkeypatch.setenv("MC_TEACHER_PATH", "/m/teacher")
    assert "MC_TEACHER_PATH" not in H.DELETED_KNOBS and H.outcome_mode() == "group" and "MC_TEACHER_PATH" in T.WORKER_ENV_KEYS
    base = {k: v for k, v in os.environ.items() if k != "MC_TEACHER_PATH"} | dict(PROMPT_VARIANT="plain", LR_SCHED="constant", LABEL="gold", TAG="p1333sw", CKPT_DIR=str(tmp_path / "ck"))
    lin = lambda **kw: re.search(r"LINEAGE=(\S+)", run_sh({**base, **kw}).stdout).group(1)  # noqa: E731
    tw = subprocess.run("printf %s /m/teacher | md5sum | cut -c1-6", shell=True, capture_output=True, text=True).stdout.strip()
    assert lin() == "mc_SPONT_PFX_gold_s2_r4096_p1333sw" and lin(MC_TEACHER_PATH="") == lin() and lin(MC_TEACHER_PATH="/m/teacher") == f"mc_SPONT_PFX_gold_s2_r4096_tw{tw}_p1333sw"
    assert lin(MC_THINK="1", MC_TEACHER_PATH="/m/teacher") == f"mc_SPONT_PFX_gold_s2_r4096_think_tw{tw}_p1333sw" != lin(MC_THINK="1", MC_TEACHER_PATH="/m/other")

def test_run_sh_refuses_resume_with_changed_env(tmp_path):
    """0926: 계보 이름에 없는 손잡이(LR 등)가 바뀌면 같은 체크포인트를 잇지 않는다(RUN_ENV.txt 대조, 드라이런도)."""
    ck = tmp_path / "ckpt"
    env = dict(os.environ, PROMPT_VARIANT="plain", LR_SCHED="constant", LABEL="gold", LR="5e-6", CKPT_DIR=str(ck))
    assert run_sh(env, "3").returncode == 0 and not (ck / "RUN_ENV.txt").exists()            # 드라이런은 쓰지 않는다
    (ck / "RUN_ENV.txt").write_text("LR=1e-6 DATA_TRAIN=x")
    bad = run_sh(env, "3")
    assert bad.returncode == 1 and "FATAL" in bad.stderr


def test_check_prompt_lengths_takes_pool_prompt_column_per_variant(tmp_path, monkeypatch):
    """pool 이 굽는 `prompt` 컬럼(`build_math_prompt(q, PROMPT_VARIANT)`)을 트레이너 관문이 받는다 — 구운 변형 = 손잡이일 때만 통과. Gemma(plain_user): 첫 메시지가 user(문제+지시) — 그 배치로 구운 행만 통과, system 배치 행은 fail-closed."""
    import inspect

    from mc import pool as P
    from mc.context import build_math_prompt
    assert "build_math_prompt(str(q), variant)" in inspect.getsource(P.main)
    probs = ["What is 1+1?", "Find x."]
    for v in ("plain_user", "plain"):
        pd.DataFrame({"problem": probs, "prompt": [build_math_prompt(q, v) for q in probs]}).to_parquet(tmp_path / f"{v}.parquet", index=False)
    for knob, ok, bad in (("plain_user", "plain_user", "plain"), ("plain", "plain", "plain_user"), ("math_opt", None, "plain")):
        monkeypatch.setenv("PROMPT_VARIANT", knob)
        assert ok is None or T.check_prompt_lengths(FakeTok(), str(tmp_path / f"{ok}.parquet"), 99999)["n"] == 2
        with pytest.raises(ValueError):
            T.check_prompt_lengths(FakeTok(), str(tmp_path / f"{bad}.parquet"), 99999)


def test_tree_score_respects_sliding_window_layers():
    """Gemma 4: 슬라이딩 층은 위치 거리 < sliding_window 만 본다 — 트리 채점(4D 마스크)이 그 창을 잃으면 일반 forward 와 갈린다(10-30 실측 8.7 nats)."""
    from transformers import Gemma4ForCausalLM, Gemma4TextConfig
    torch.manual_seed(0)
    c = Gemma4TextConfig(vocab_size=300, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                         global_head_dim=32, sliding_window=8, hidden_size_per_layer_input=8, vocab_size_per_layer_input=300, num_kv_shared_layers=1, max_position_embeddings=256,
                         layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"])
    m = Gemma4ForCausalLM(c).eval()
    ids, t = torch.randint(5, 300, (60,)).tolist(), 40
    blk = ids[10:22]
    with torch.no_grad():
        lg = m(input_ids=torch.tensor([ids[:t] + blk])).logits[0].float().log_softmax(-1)
    ref = [lg[t - 1 + j, blk[j]].item() for j in range(1, len(blk))]
    out = T.tree_score(m, ids, [(t, blk, len(blk) - 1)], per_token=True)[0]
    assert max(abs(a - b) for a, b in zip(ref, out)) < 1e-3


def test_shard_adam_splits_like_fsdp_and_loses_nothing():
    import torch
    from mc.ref_worker import shard_adam
    v = torch.arange(10.0)
    parts = [shard_adam({"state": {0: {"step": torch.tensor(30.0), "exp_avg": v}}, "param_groups": []}, r, 4)["state"][0] for r in range(4)]
    assert all(p["exp_avg"].numel() == 3 and p["step"] == 30 for p in parts)
    assert torch.equal(torch.cat([p["exp_avg"] for p in parts])[:10], v)
