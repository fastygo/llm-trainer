"""Assistant-only SFT loss: mask prompt tokens so the loss is on the reply.

TRL 0.13 (pinned in worker/requirements-train.txt) has no SFTConfig
completion_only_loss. We tokenize ourselves and set labels=-100 on the prompt.
"""

from __future__ import annotations

import inspect
from typing import Any


MASK_ID = -100


def filter_ctor_kwargs(init: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Keep kwargs the constructor accepts. Drops flags added in newer TRL."""
    params = inspect.signature(init).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in params}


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


def tokenize_prompt_completion(
    tokenizer: Any,
    prompt: str,
    completion: str,
    max_seq: int,
) -> dict[str, list[int]]:
    """Tokenize prompt+completion and mask prompt labels with MASK_ID (-100)."""
    cap = max_seq if max_seq > 0 else None
    prompt_ids = list(_encode_ids(tokenizer, prompt, cap))
    if cap is not None:
        room = max(0, cap - len(prompt_ids))
        completion_ids = list(_encode_ids(tokenizer, completion, room))
    else:
        completion_ids = list(_encode_ids(tokenizer, completion, None))
    eos = getattr(tokenizer, "eos_token_id", None)
    if eos is not None and (not completion_ids or completion_ids[-1] != int(eos)):
        if cap is None or len(prompt_ids) + len(completion_ids) < cap:
            completion_ids = completion_ids + [int(eos)]
    full = prompt_ids + completion_ids
    if cap is not None:
        full = full[:cap]
    prompt_len = min(len(prompt_ids), len(full))
    labels = mask_prompt_labels(full, prompt_len)
    return {
        "input_ids": full,
        "attention_mask": [1] * len(full),
        "labels": labels,
    }


def _encode_ids(tokenizer: Any, text: str, max_len: int | None) -> list[int]:
    """Encode text; honor max_len via tokenizer truncation and a hard slice.

    max_len None means no cap. max_len 0 means empty (no remaining room).
    """
    if max_len is not None and max_len <= 0:
        return []
    kwargs: dict[str, Any] = {"add_special_tokens": False}
    if max_len is not None:
        kwargs["truncation"] = True
        kwargs["max_length"] = max_len
    try:
        ids = list(tokenizer(text, **kwargs)["input_ids"])
    except TypeError:
        ids = list(tokenizer(text, add_special_tokens=False)["input_ids"])
    if max_len is not None:
        return ids[:max_len]
    return ids
