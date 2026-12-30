"""Assistant-only SFT loss: mask prompt tokens so the loss is on the reply."""

from __future__ import annotations

from typing import Any


MASK_ID = -100


def mask_prompt_labels(full_ids: list[int], prompt_len: int) -> list[int]:
    """Return labels where prompt token positions are MASK_ID (-100)."""
    if prompt_len < 0 or prompt_len > len(full_ids):
        raise ValueError("prompt_len out of range")
    return [MASK_ID] * prompt_len + list(full_ids[prompt_len:])


def last_assistant_content(messages: list[dict[str, Any]] | None) -> str:
    for m in reversed(messages or []):
        if str(m.get("role") or "") == "assistant":
            return str(m.get("content") or "")
    return ""


def prompt_messages(messages: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Turns that are not the final assistant reply."""
    msgs = list(messages or [])
    if msgs and str(msgs[-1].get("role") or "") == "assistant":
        return msgs[:-1]
    return msgs


def split_prompt_completion(
    messages: list[dict[str, Any]] | None,
    context: Any = None,
    tokenizer: Any = None,
    format_chat_prompt: Any = None,
) -> tuple[str, str]:
    """Split a chat into prompt (no last assistant) and completion (assistant)."""
    if format_chat_prompt is None:
        raise ValueError("format_chat_prompt is required")
    prompt = format_chat_prompt(prompt_messages(messages), context, tokenizer, add_generation_prompt=True)
    completion = last_assistant_content(messages)
    return prompt, completion
