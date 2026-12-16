# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a84_sft_train.py (2026-11-09); only path lines differ (tests/check_copies.py).
r"""a84 SFT trainer (single GPU, no wandb) for the offline SFT baselines — data from a84_sft_data.py (fixed draw order).

One sequence per micro-step (no padding): ids = context (chat prompt + prefix, no loss) + target (+ <|im_end|>, loss).
Loss = Σ token CE / (loss tokens in the global batch) — token-mean over the batch, as in verl/HF SFT. bf16 model on GPU with
gradient checkpointing; gradients accumulated in fp32 on GPU (post-accumulate hooks); AdamW with fp32 master weights and fp32
moments kept in pinned CPU memory and streamed through the GPU per tensor (fits 4B full fine-tuning in ~40 GB). The lm_head
is applied only on loss positions, in checkpointed chunks (no 151k-vocab logits over the whole context).
Output = HF safetensors model dir (+ tokenizer, train_log.jsonl, TRAIN_DONE) — no merge step needed.

usage: a84_sft_train.py --data X.jsonl --model BASE --out DIR [--bs 64 --lr 1e-5 --wd 0.01 --warmup 0.03 --clip 1.0 --seed 3]
       (--device cpu --dtype float32 for the CPU test with a tiny model)
"""
from __future__ import annotations
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import os; sys.path.insert(0, os.environ.get("RLBT_REPO", _REPO))
sys.path.insert(0, os.environ.get("RLBT_SETUP_DATA", str(Path(__file__).resolve().parents[3] / "s4_setup" / "data")))


class OffloadAdamW:
    """AdamW (decoupled wd, bias correction) with fp32 master/m/v on CPU; grads = fp32 GPU accumulators."""

    def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-8, wd=0.01, device="cuda"):
        import torch
        pin = device != "cpu" and torch.cuda.is_available()
        self.params, self.lr, self.b1, self.b2, self.eps, self.wd, self.t = list(params), lr, *betas, eps, wd, 0
        self.master = [p.detach().float().cpu() for p in self.params]
        self.m = [torch.zeros_like(x) for x in self.master]
        self.v = [torch.zeros_like(x) for x in self.master]
        if pin:
            self.master, self.m, self.v = ([x.pin_memory() for x in xs] for xs in (self.master, self.m, self.v))
        self.acc = [torch.zeros(p.shape, dtype=torch.float32, device=p.device) for p in self.params]
        for p, a in zip(self.params, self.acc):
            p.register_post_accumulate_grad_hook(self._hook(a))

    @staticmethod
    def _hook(acc):
        def f(p):
            acc.add_(p.grad)
            p.grad = None
        return f

    def grad_norm(self) -> float:
        import torch
        return float(torch.sqrt(sum((a.double() ** 2).sum() for a in self.acc)).item())

    def step(self, lr: float, clip: float) -> float:
        import torch
        gn = self.grad_norm()
        scale = min(1.0, clip / (gn + 1e-6)) if clip > 0 else 1.0
        self.t += 1
        bc1, bc2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        with torch.no_grad():
            for p, a, w, m, v in zip(self.params, self.acc, self.master, self.m, self.v):
                dev = a.device
                wg, mg, vg = (x.to(dev, non_blocking=True) for x in (w, m, v))
                g = a.mul_(scale)
                mg.mul_(self.b1).add_(g, alpha=1 - self.b1)
                vg.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
                wg.mul_(1 - lr * self.wd)
                wg.addcdiv_(mg / bc1, (vg / bc2).sqrt_().add_(self.eps), value=-lr)
                w.copy_(wg, non_blocking=True)
                m.copy_(mg, non_blocking=True)
                v.copy_(vg, non_blocking=True)
                p.data.copy_(wg)
                a.zero_()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        return gn


def lr_at(step: int, total: int, base: float, warmup: float) -> float:
    """linear warmup (ceil(warmup·total) steps) then cosine to 0; step is 0-based."""
    w = max(1, math.ceil(warmup * total))
    if step < w:
        return base * (step + 1) / w
    return base * 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, total - w)))


def seq_loss(model, ids, n_ctx: int, chunk: int):
    """Σ CE over target tokens (positions n_ctx..L-1 predicted from hidden n_ctx-1..L-2)."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    x = torch.tensor([ids], device=model.device)
    h = model.model(input_ids=x, use_cache=False).last_hidden_state[0, n_ctx - 1:-1]
    y = x[0, n_ctx:]
    head = model.lm_head

    def ce(hh, yy):
        return F.cross_entropy(head(hh).float(), yy, reduction="sum")
    return sum(checkpoint(ce, h[s:s + chunk], y[s:s + chunk], use_reentrant=False) for s in range(0, len(y), chunk))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    for k in ("--data", "--model", "--out"):
        ap.add_argument(k, required=True)
    for k, t, d in (("--bs", int, 64), ("--lr", float, 1e-5), ("--wd", float, 0.01), ("--warmup", float, 0.03),
                    ("--clip", float, 1.0), ("--seed", int, 3), ("--chunk", int, 2048), ("--max_steps", int, 0)):
        ap.add_argument(k, type=t, default=d)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    a = ap.parse_args(argv)
    import torch
    from transformers import AutoModelForCausalLM

    from a84_sft_data import Enc
    torch.manual_seed(a.seed)
    out = Path(a.out)
    if (out / "TRAIN_DONE").exists():
        print(f"[a84] already trained: {out}")
        return 0
    rows = [json.loads(x) for x in open(a.data) if x.strip()]
    steps = len(rows) // a.bs if not a.max_steps else min(a.max_steps, len(rows) // a.bs)
    assert steps > 0, f"{len(rows)} rows < bs {a.bs}"
    enc = Enc(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype), attn_implementation="sdpa")
    model.to(a.device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    opt = OffloadAdamW([p for p in model.parameters() if p.requires_grad], a.lr, wd=a.wd, device=a.device)
    tmp = out.with_name(out.name + ".partial")
    tmp.mkdir(parents=True, exist_ok=True)
    log = open(tmp / "train_log.jsonl", "w")
    t0 = time.time()
    for s in range(steps):
        batch = rows[s * a.bs:(s + 1) * a.bs]
        seqs = [(enc.context(r["problem"], r["prefix"]), enc.target(r["target"])) for r in batch]
        n_loss = sum(len(t) for _, t in seqs)
        tot, ntok, ts = 0.0, 0, time.time()
        for c, t in seqs:
            loss = seq_loss(model, c + t, len(c), a.chunk)
            (loss / n_loss).backward()
            tot += float(loss.detach())
            ntok += len(c) + len(t)
        lr = lr_at(s, steps, a.lr, a.warmup)
        gn = opt.step(lr, a.clip)
        rec = {"step": s + 1, "steps": steps, "loss": tot / n_loss, "lr": lr, "grad_norm": gn, "loss_tokens": n_loss,
               "tokens": ntok, "tok_per_s": round(ntok / (time.time() - ts), 1), "elapsed_min": round((time.time() - t0) / 60, 2),
               "mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1) if a.device != "cpu" else None}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)
    model.config.use_cache = True
    model.save_pretrained(tmp, safe_serialization=True)
    enc.tok.save_pretrained(tmp)
    gc = Path(a.model) / "generation_config.json"
    if gc.exists():
        shutil.copy(gc, tmp / "generation_config.json")
    (tmp / "TRAIN_DONE").write_text(json.dumps({"steps": steps, "bs": a.bs, "lr": a.lr, "data": a.data, "seed": a.seed,
                                                "minutes": round((time.time() - t0) / 60, 1)}) + "\n")
    log.close()
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    print(f"[a84] saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
