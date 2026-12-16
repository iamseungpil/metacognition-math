"""관문 G4 — 1턴 프롬프트가 현행 `math_opt` 와 바이트 동일 · 합의 상태 자 · 프롬프트 변형 손잡이."""
from __future__ import annotations

import pytest

from mc import context as ctx

PROBLEMS = [
    "What is $1+1$?",
    "Find the minimum value of $x^2+2x+3$.",
    r"Let $f(x)=\frac{1}{x}$. Compute $f(2)$.",
    "How many primes are below 10?",
    r"Solve $\sin\theta = \tfrac12$ for $0\le\theta<2\pi$.",
]


class FakeTok:
    """chat 템플릿 대역 — 두 경로가 **같은 메시지**를 넘기는지만 본다(실 토크나이저는
    test_context_real_tokenizer 가 있으면 쓴다)."""

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True,
                            enable_thinking=False):
        return "".join(f"<|{m['role']}|>{m['content']}" for m in msgs) + "<|assistant|>"


def test_turn1_prompt_byte_identical_to_math_opt():
    from src.metacot.math_meta_prompt import render_generation_prompt
    tok = FakeTok()
    for p in PROBLEMS:
        assert ctx.turn1_prompt(tok, p) == render_generation_prompt(tok, "math_opt", p)


def test_agreement_state_is_the_shared_ruler():
    from src.training.trial2 import agreement_state as ref
    for ans in (["3"] * 8, ["3"] * 6 + ["9", "9"], ["3"] * 3 + ["9"] * 3 + ["1", "2"],
                ["", ""] + ["3"] * 6, [""] * 8):
        assert ctx.agreement_state(ans) == ref(ans)


def test_plain_prompt_is_math_opt_minus_the_paragraph():
    removed = ctx._PERMISSION + ctx._BLOCK + ctx._DECISION
    assert ctx.SOLVE_MATH_OPT.count(removed) == 1
    assert ctx.SOLVE_MATH_PLAIN == ctx.SOLVE_MATH_OPT.replace(removed, "")
    assert "<meta>" not in ctx.SOLVE_MATH_PLAIN and "metacognitive" not in ctx.SOLVE_MATH_PLAIN


def test_prompt_variant_knob_drives_every_consumer(monkeypatch):
    monkeypatch.delenv("PROMPT_VARIANT", raising=False)
    assert ctx.default_variant() == "math_opt"                 # 미설정 = 옛 동작
    assert ctx.build_math_prompt("q")[0]["content"] == ctx.SOLVE_MATH_OPT
    monkeypatch.setenv("PROMPT_VARIANT", "plain")
    assert ctx.build_math_prompt("q")[0]["content"] == ctx.SOLVE_MATH_PLAIN
    assert ctx.build_math_prompt("q", "math_opt")[0]["content"] == ctx.SOLVE_MATH_OPT
    monkeypatch.setenv("PROMPT_VARIANT", "nope")
    with pytest.raises(ValueError):
        ctx.default_variant()


def test_plain_user_variant_puts_the_instruction_in_the_user_turn(monkeypatch):
    """Gemma 4 (a138): system 턴 없이 [user: 문제 + 빈 줄 + plain 지시] — Qwen `plain` 배치는 그대로, 머리(head_variant)도 따라간다."""
    m = ctx.build_math_prompt("  q ", "plain_user")
    assert m == [{"role": "user", "content": "q\n\n" + ctx.SOLVE_MATH_PLAIN}]
    assert ctx.build_math_prompt("q", "plain")[0] == {"role": "system", "content": ctx.SOLVE_MATH_PLAIN}
    monkeypatch.setenv("PROMPT_VARIANT", "plain_user")
    assert ctx.default_variant() == "plain_user" and ctx.head_variant() == "plain_user"
    assert ctx.build_math_prompt("q") == m[:1] and ctx.build_math_prompt("q")[0]["content"].endswith(ctx.MATH_CLOSING)
    monkeypatch.setenv("PROMPT_VARIANT", "plain")
    assert ctx.head_variant() == "plain"
    monkeypatch.delenv("PROMPT_VARIANT")
    assert ctx.head_variant() == "plain"                       # 옛 하드코딩 "plain" 과 같다
    monkeypatch.setenv("PROMPT_VARIANT", "base_boxed")         # 12-09 Qwen3-4B-Base: public RLRT format, head follows
    assert ctx.build_math_prompt(" q ") == [{"role": "user", "content": "q\nPlease reason step by step, and put your final answer within \\boxed{}."}] and ctx.head_variant() == "base_boxed"


Q17 = __import__("scripts.exp.paths", fromlist=["P"]).P["models"] + "/Qwen3-1.7B"


@pytest.mark.skipif(not __import__("os").path.isdir(Q17), reason="Qwen3-1.7B tokenizer missing")
def test_mc_think_switch_real_qwen3_tokenizer(monkeypatch):
    """11-06 MC_THINK: 미설정 → 빈 생각 블록(옛 판 그대로) · 1 → 없음 · 눈 가린 선생님 머리(fork_head "")만 여는 말을 얻는다."""
    from transformers import AutoTokenizer

    from mc.train_hook import fork_head
    tok = AutoTokenizer.from_pretrained(Q17)
    monkeypatch.setenv("PROMPT_VARIANT", "plain")
    monkeypatch.delenv("MC_THINK", raising=False)
    off = ctx.turn1_prompt(tok, "What is 1+1?")
    assert off.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert fork_head(tok, "What is 1+1?", "") == tok.encode(off, add_special_tokens=False)
    monkeypatch.setenv("MC_THINK", "1")
    on = ctx.turn1_prompt(tok, "What is 1+1?")
    assert on.endswith("<|im_start|>assistant\n") and "</think>" not in on and on == off[:-len("<think>\n\n</think>\n\n")]
    head = tok.encode(on, add_special_tokens=False)
    assert fork_head(tok, "What is 1+1?", "") == head + [151667, 198]                             # "<think>\n"
    assert fork_head(tok, "What is 1+1?", "<think>\nx") == head + tok.encode("<think>\nx", add_special_tokens=False)
    monkeypatch.setenv("MC_THINK", "yes")
    with pytest.raises(ValueError):
        ctx.think_on()
