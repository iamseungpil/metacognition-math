"""ref 워커 + `mc_tree_score` — **모듈 최상위** 클래스라 Ray cloudpickle 이 참조로 싣는다(함수 안 클래스는 값으로 실려 verl `register` 의 전역(transfer_queue)까지 끌고 가다 즉사, 0924). 워커는 PYTHONPATH 로 mc 를 읽는다."""
import copy
import os

import torch
import verl.utils.torch_functional as vf
from verl.single_controller.base.decorator import Dispatch, register
from verl.workers.engine_workers import ActorRolloutRefWorker


def _chunked_entropy(logits):
    """수정 75: verl 비-rmpad 경로는 엔트로피를 전체 [T, 어휘] 로 한 번에 계산(softmax·곱 임시 ≈ 2 × 16 GiB, 26.7k 말에서 OOM). 같은 값을 2,048 행씩 계산하는 verl 내장 함수로 바꾼다(모든 팔 공통, 값 동일)."""
    x = logits.reshape(-1, logits.shape[-1])
    h = LeanEntropy.apply(x) if torch.is_grad_enabled() and x.requires_grad else vf.entropy_from_logits_with_chunking(x)
    return h.reshape(logits.shape[:-1])


class LeanEntropy(torch.autograd.Function):
    """11-07 a184 (entropy_coeff > 0 only): forward = the same verl chunked function (same values); backward recomputes per CH rows dH/dz = -p (log p + H) instead of keeping every chunk's fp32 softmax for autograd (~2.5 GB / 2,048 rows -> OOM at 15k tokens)."""
    CH = 1024

    @staticmethod
    def forward(ctx, z):
        ctx.save_for_backward(z)
        return vf.entropy_from_logits_with_chunking(z)

    @staticmethod
    def backward(ctx, g):
        (z,), C = ctx.saved_tensors, LeanEntropy.CH
        out = torch.empty_like(z)
        for a in range(0, z.shape[0], C):
            lp = z[a:a + C].float().log_softmax(-1); p = lp.exp()
            out[a:a + C] = (-g[a:a + C, None].float() * p * (lp + (-(p * lp).sum(-1, keepdim=True)))).to(z.dtype)
        return out


vf.entropy_from_logits = _chunked_entropy   # 워커가 이 모듈을 실을 때(두 역할 모두 MCRefWorker) 적용


# ── 수정 93 OPSD 손실 — 학생 로짓을 선생님 상위 K 자리에서 읽어 KL(p̂_T ‖ p_S) (verl 0.9 엔진의 distillation_use_topk 걸이 재사용) ──────────
class TopKLogp(torch.autograd.Function):
    """log_softmax(logits[rows]).gather(ids) — 어휘 전체 [W, V] 사본·softmax 를 만들지 않고 CH 줄씩(순전파는 lse 만 저장, 역전파는 logits 에서 다시 계산). logits [N, V](bf16) · rows [W] 줄 번호 · ids [W, K] → [W, K] fp32. 기울기 = 로짓 모양 하나(`zeros_like`) — 로그확률 경로의 기울기와 같은 크기."""
    CH = 512

    @staticmethod
    def forward(ctx, logits, rows, ids):
        out, lse = ids.new_empty(ids.shape, dtype=torch.float32), ids.new_empty(len(rows), dtype=torch.float32)
        for a in range(0, len(rows), TopKLogp.CH):
            x = logits[rows[a:a + TopKLogp.CH]].float()
            lse[a:a + TopKLogp.CH] = z = torch.logsumexp(x, -1)
            out[a:a + TopKLogp.CH] = x.gather(-1, ids[a:a + TopKLogp.CH]) - z[:, None]
        ctx.save_for_backward(logits, rows, ids, lse)
        return out

    @staticmethod
    def backward(ctx, g):
        logits, rows, ids, lse = ctx.saved_tensors
        gl = torch.zeros_like(logits)
        for a in range(0, len(rows), TopKLogp.CH):
            r, gc = rows[a:a + TopKLogp.CH], g[a:a + TopKLogp.CH]
            d = -(logits[r].float() - lse[a:a + TopKLogp.CH, None]).exp() * gc.sum(-1, keepdim=True)
            gl[r] = d.scatter_add_(-1, ids[a:a + TopKLogp.CH], gc).to(gl.dtype)
        return gl, None, None


def opsd_kl(tl, ls):
    """창 말 KL(p̂_T‖p_S)(수정 93) — tl = 선생님 상위 K log p · ls = 그 K 자리의 학생 log p(둘 다 전체 어휘 기준), p̂_T = 선생님 상위 K 재정규화. (11-06 역방향 PFX_OPSD_DIR=rev 는 12-06 삭제: docs/TRIED_AXES_1205.md «keep forward».)"""
    return (tl.softmax(-1) * (tl.log_softmax(-1) - ls)).sum(-1)


TOPK_HOOK = None


def opsd_kl_rows(logits, data):
    """[1, N, V] 학생 로짓(마이크로배치 이어 붙임) → {"opsd_kl": [1, N]}: 창 말 t(행 s)의 KL 은 그 말을 예측하는 줄 off_s + 프롬프트_s − 1 + t 에만(`no_padding_2_padding` 과 같은 자리). p̂_T = 선생님 상위 K 재정규화, log p_S = 학생 전체 어휘 log-softmax 의 그 자리 값; 기울기는 학생 쪽만."""
    lg, am, T = logits[0], data["attention_mask"], data["opsd_mask"].shape[1]
    P = data["prompts"].shape[1]
    pl, rl = am[:, :P].sum(1), am[:, P:].sum(1)
    base = (pl + rl).cumsum(0) - rl - 1
    s, t = ((data["opsd_mask"] > 0) & (torch.arange(T, device=lg.device)[None] < rl[:, None])).nonzero(as_tuple=True)
    rows, tl = base[s] + t, data["opsd_lp"][s, t].float()
    ls = (TOPK_HOOK or TopKLogp.apply)(lg, rows, data["opsd_ids"][s, t].long())   # 11-07: MC_LEAN_LOGITS 는 log p 와 한 함수(LeanLogp)로
    kl = opsd_kl(tl, ls)
    return {"opsd_kl": lg.new_zeros(lg.shape[0], dtype=torch.float32).index_put((rows,), kl)[None]}


def opsd_loss(config, model_output=None, data=None, dp_group=None, student_logits=None):
    """verl `ppo_loss` + λ·OPSD 항. 엔진이 (1) 로짓 처리기로 `student_logits=` 를 주고 (2) 마지막에 `model_output=` 으로 부른다. 배치에 opsd_* 가 없으면 `ppo_loss` 그대로. 정규화 = 정책 손실과 같은 토큰 평균(`agg_loss` + 미니배치 전체 응답 말 수) → λ 와 결과 adv 가 같은 자(말당)에 놓인다."""
    from verl.trainer.ppo.core_algos import agg_loss
    from verl.utils.metric import AggregationType, Metric
    from verl.workers.utils.losses import ppo_loss
    from verl.workers.utils.padding import no_padding_2_padding
    if student_logits is not None:
        return opsd_kl_rows(student_logits, data)
    loss, metrics = ppo_loss(config, model_output, data, dp_group)
    if "opsd_mask" in data.keys():
        assert "opsd_kl" in model_output, "[MC] OPSD: 로짓 처리기가 불리지 않았다(distillation_use_topk 걸이 / use_fused_kernels 확인)"
        kl, w = no_padding_2_padding(model_output["opsd_kl"], data), data["opsd_mask"]   # w = 창 안 선생님 가중(1, PFX_OPSD_DECAY 면 드라이버가 실은 스텝 계수)
        if "gate_sign" in data.keys():            # 12-08 PFX_OPSD_GATE=outcome (`mc.train_hook.opsd_gate`): mixed-group rows keep a token only where sign·(lp_T − lp_S) > 0, lp_S = current student log p (detached); normaliser unchanged
            w = w * torch.where(data["gate_sign"] == 0, 1.0, (data["gate_sign"] * (data["gate_lp"] - no_padding_2_padding(model_output["log_probs"], data).detach()) > 0).float())
        m = w > 0
        loss = loss + float(os.environ.get("PFX_OPSD_COEF") or 1.0) * agg_loss(kl * w, m, config.loss_agg_mode, **config.global_batch_info)
        metrics["opsd/kl_sum"], metrics["opsd/tok"] = (Metric(AggregationType.SUM, v) for v in ((kl.detach() * m).sum(), m.sum()))
    return loss, metrics


def patch_opsd():
    """OPSD 손실 설치(PFX_OPSD_K 가 있는 잡만): ①엔진 워커의 손실 함수 ②학습 마이크로배치에 opsd_* 가 있으면 `distillation_use_topk` 걸이를 켠다 (`_update_actor` 는 이 걸이를 verl 자체 distillation 설정으로만 켜므로). flash-attn 교차엔트로피(제자리 역전파)는 로짓을 덮어써 순서가 꼬이므로 거부."""
    import verl.utils.tensordict_utils as tu
    import verl.workers.engine_workers as ew
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead as E
    if vf.FLAH_ATTN_CROSS_ENTROPY_LOSS_AVAILABLE and os.environ.get("VERL_DISABLE_FLASH_ATTN_CE") != "1":
        raise RuntimeError("[MC] OPSD: flash-attn 교차엔트로피가 로짓을 제자리로 덮어쓴다 — VERL_DISABLE_FLASH_ATTN_CE=1")
    ew.ppo_loss, orig = opsd_loss, E.forward_step

    def forward_step(self, micro_batch, loss_function, forward_only):
        if "opsd_mask" in micro_batch.keys() and not forward_only:
            assert not tu.get_non_tensor_data(data=micro_batch, key="use_fused_kernels", default=False), "[MC] OPSD 는 use_fused_kernels 와 함께 못 쓴다"
            tu.assign_non_tensor(micro_batch, distillation_use_topk=True)
        return orig(self, micro_batch, loss_function, forward_only)
    E.forward_step = forward_step


if int(os.environ.get("PFX_OPSD_K") or 0):
    patch_opsd()


# ── 11-07 MC_LEAN_LOGITS=1: 메모리만(같은 커널·같은 값). verl 비-rmpad 경로는 한 행 [T, 어휘] 로짓을 순전파에 4벌(모델 출력 · ÷온도 · narrow+cat ·
#    bf16 행별 log_softmax 출력 저장), 역전파에 기울기 3–4벌(log p · 선생님 상위 K · select/slice 복사) 든다 → 9,000+12,288 말에서 OOM(11-06 두 번).
class LeanLogp(torch.autograd.Function):
    """log p(라벨) = bf16 `logprobs_from_logits_v2`(행별 log_softmax → gather) 와 같은 커널을 CH 행씩 + 선생님 창 줄(rows)의 상위 K 학생 log p(= TopKLogp). 출력은 저장하지 않고 역전파에서 다시 계산; 기울기는 로짓 모양 한 벌(두 항을 bf16 으로 더함 = autograd 의 합과 같은 값)."""
    CH = 1024

    @staticmethod
    def forward(ctx, logits, labels, rows, ids):
        out, C = logits.new_empty(labels.shape), LeanLogp.CH
        for a in range(0, len(labels), C):
            out[a:a + C] = logits[a:a + C].log_softmax(-1).gather(-1, labels[a:a + C, None])[:, 0]
        ls, lse = ids.new_empty(ids.shape, dtype=torch.float32), ids.new_empty(len(rows), dtype=torch.float32)
        for a in range(0, len(rows), TopKLogp.CH):
            x = logits[rows[a:a + TopKLogp.CH]].float()
            lse[a:a + TopKLogp.CH] = z = torch.logsumexp(x, -1)
            ls[a:a + TopKLogp.CH] = x.gather(-1, ids[a:a + TopKLogp.CH]) - z[:, None]
        ctx.save_for_backward(logits, labels, rows, ids, lse)
        return out, ls

    @staticmethod
    def backward(ctx, g, gk):
        logits, labels, rows, ids, lse = ctx.saved_tensors
        gl, C = torch.empty_like(logits), LeanLogp.CH
        g = torch.zeros_like(labels, dtype=logits.dtype) if g is None else g
        for a in range(0, len(labels), C):
            o = logits[a:a + C].log_softmax(-1)
            gl[a:a + C] = torch._log_softmax_backward_data(torch.zeros_like(o).scatter_(-1, labels[a:a + C, None], g[a:a + C, None].to(o.dtype)), o, -1, o.dtype)
            i0, i1 = (int(torch.searchsorted(rows, v)) for v in (a, a + C))       # rows 는 오름차순(opsd_kl_rows)
            if gk is not None and i1 > i0:
                r, gc = rows[i0:i1], gk[i0:i1]
                d = -(logits[r].float() - lse[i0:i1, None]).exp() * gc.sum(-1, keepdim=True)
                gl[r] = gl[r] + d.scatter_add_(-1, ids[i0:i1], gc).to(gl.dtype)
        return gl, None, None, None


def lean_outputs(self, output, output_args, micro_batch, logits_processor_func, orig):
    """한 행 마이크로배치(ppo/log_prob micro 1)·비-rmpad·bf16 일 때만: 온도 1 이면 나눗셈 생략(x/1 = x), cat 대신 view, log p 와 선생님 상위 K 를 LeanLogp 한 번으로. 그 밖은 원래 함수."""
    global TOPK_HOOK
    import verl.utils.tensordict_utils as tu
    g = lambda k, d=False: tu.get_non_tensor_data(data=micro_batch, key=k, default=d)  # noqa: E731
    lg, temp = getattr(output, "logits", None), output_args.get("temperature")
    if (g("use_remove_padding", True) or g("use_fused_kernels") or g("calculate_sum_pi_squared") or type(lg) is not torch.Tensor
            or lg.shape[0] != 1 or lg.dtype not in (torch.bfloat16, torch.float16) or temp is None):
        return orig(self, output, output_args, micro_batch, logits_processor_func)
    cu = micro_batch["input_ids"].offsets(); n = int(cu[-1]); nest = lambda v: torch.nested.nested_tensor_from_jagged(v, cu)  # noqa: E731
    if not bool((temp == 1).all()):
        lg = lg / temp.clamp(min=1e-8).unsqueeze(-1).unsqueeze(-1).to(lg.dtype)
    rm, out, got = (lg.view(n, -1) if lg.shape[1] == n else lg[0, :n]), {}, {}
    lab = output_args["input_ids_rmpad_rolled"]

    def hook(_lg, rows, ids):                     # 처리기의 상위 K 자리 → log p 와 같은 함수(기울기는 rm 으로만)
        got["lp"], ls = LeanLogp.apply(rm, lab, rows, ids)
        return ls
    if g("distillation_use_topk"):
        TOPK_HOOK = None if g("distillation_only") else hook
        try:
            res = logits_processor_func(student_logits=rm.unsqueeze(0), data=micro_batch)
        finally:
            TOPK_HOOK = None
        for k, v in res.items():
            assert v.squeeze(0).shape == (n,), f"{k} {tuple(v.shape)} vs {n}"
            out[k] = nest(v.squeeze(0))
    if not g("distillation_only"):
        out["log_probs"] = nest(got["lp"] if "lp" in got else LeanLogp.apply(rm, lab, lab.new_empty(0), lab.new_empty(0, 1))[0])
    if g("calculate_entropy"):
        f = vf.entropy_from_logits
        out["entropy"] = nest((torch.utils.checkpoint.checkpoint(f, lg, use_reentrant=False) if self.engine_config.entropy_checkpointing else f(lg))[0, :n])
    return out


def patch_lean_logits():
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead as E
    orig = E.prepare_model_outputs
    E.prepare_model_outputs = lambda self, output, output_args, micro_batch, logits_processor_func: lean_outputs(
        self, output, output_args, micro_batch, logits_processor_func, orig)


if os.environ.get("MC_LEAN_LOGITS") == "1":
    patch_lean_logits()


def shard_adam(state, rank, world):
    """Adam state of a one-GPU checkpoint (one flat vector per FSDP block) -> the part of `rank`, split as FSDP splits its flat parameters."""
    from torch.distributed.fsdp._flat_param import FlatParamHandle
    cut = lambda v: FlatParamHandle._get_shard(v, rank, world)[0] if v.dim() else v   # noqa: E731
    return {**state, "state": {i: {k: cut(v) for k, v in st.items()} for i, st in state["state"].items()}}


def patch_resume_from_one_gpu():
    """12-17: a run saved on one GPU can continue on several. Only used when the checkpoint has the one-GPU files and none for the current number of GPUs."""
    import torch
    from torch.distributed.fsdp import FullStateDictConfig, StateDictType
    from verl.utils.checkpoint import fsdp_checkpoint_manager as F
    cls = F.FSDPCheckpointManager; orig = cls.load_checkpoint

    def load(self, local_path, *args, **kw):
        f = lambda what, w, r: os.path.join(local_path or "", f"{what}_world_size_{w}_rank_{r}.pt")   # noqa: E731
        if not local_path or self.world_size == 1 or os.path.exists(f("model", self.world_size, 0)) or not os.path.exists(f("model", 1, 0)):
            return orig(self, local_path, *args, **kw)
        read = lambda what: torch.load(f(what, 1, 0), map_location="cpu", weights_only=False, mmap=True)   # noqa: E731
        with F.get_fsdp_state_ctx(self.model, StateDictType.FULL_STATE_DICT, FullStateDictConfig(), None):
            self.model.load_state_dict(read("model"))
        if self.should_load_optimizer:
            sd = shard_adam(read("optim"), self.rank, self.world_size)
            for i, p in enumerate(p for g in self.optimizer.param_groups for p in g["params"]):
                assert sd["state"][i]["exp_avg"].numel() == p.numel(), (i, sd["state"][i]["exp_avg"].shape, p.shape)
            self.optimizer.load_state_dict(sd)
        if self.should_load_extra and self.lr_scheduler is not None:
            self.lr_scheduler.load_state_dict(read("extra_state")["lr_scheduler"])
        print(f"[MC] rank {self.rank}/{self.world_size}: continued from a one-GPU checkpoint {local_path}", flush=True)
    cls.load_checkpoint = load


patch_resume_from_one_gpu()


class MCRefWorker(ActorRolloutRefWorker):
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):   # MC_TEACHER_PATH(12-03, back 12-08): 얼린 ref(= 선생님·`mc_tree_score`) 무게만 이 경로(토크나이저·구조 같다고 가정) · 비면 verl 그대로
        if (tp := os.environ.get("MC_TEACHER_PATH", "")) and self.role == "ref":   # 복사본만 바꾼다 — 같은 프로세스 actor 와 config 를 공유할 수 있다(피클 한 덩어리)
            from omegaconf import open_dict
            with open_dict(cfg := copy.deepcopy(self.config)):
                cfg.model.tokenizer_path, cfg.model.path = cfg.model.get("tokenizer_path") or cfg.model.path, tp
            self.config = cfg
            print(f"[MC] teacher weights = {tp}", flush=True)
        return super().init_model()

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def mc_tree_score(self, trees, per_token=False, topk=0):
        """trees = [(접두 ids, [(t, 토큰열, m)])] → 이어 붙인 블록 점수(`mc.shift_check.score_trees` — 검증과 같은 채점기, TREE_MAX 나누기·OOM 반분). 장치 = 현재 cuda(매개변수 오프로드면 매개변수는 cpu). 채점 = 얼린 ref."""
        import torch

        from mc.shift_check import score_trees
        eng = self.ref.engine
        with eng.eval_mode(), torch.no_grad():
            return score_trees(eng.module, trees, dev=torch.device("cuda", torch.cuda.current_device()), per_token=per_token, topk=topk)
