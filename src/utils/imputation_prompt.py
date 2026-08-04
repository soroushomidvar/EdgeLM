"""Small chat-template helpers."""

from __future__ import annotations


def thinking_off_kwargs(tokenizer):
    """Extra apply_chat_template kwargs that disable a model's "thinking"
    mode when its chat template supports it (Qwen3 references
    `enable_thinking` in its Jinja template). Returns {} for every other
    model so Qwen2.5 / Gemma / Llama / Mistral are unaffected.

    The wrangling tasks want a short JSON answer, not chain-of-thought; with
    thinking on, a Qwen3 model spends the whole generation budget emitting
    <think> tokens and never reaches the answer.
    """
    tmpl = getattr(tokenizer, "chat_template", None) or ""
    if "enable_thinking" in tmpl:
        return {"enable_thinking": False}
    return {}
