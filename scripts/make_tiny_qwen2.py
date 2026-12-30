#!/usr/bin/env python3
"""Write a tiny random Qwen2 checkpoint so CPU smoke does not need Hugging Face Hub."""

from __future__ import annotations

import argparse
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.processors import ByteLevel as ByteLevelProcessor
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

# Cover recipe maxSeqLen (64, tests overlay 128) plus DPO prompt+response and specials.
TINY_MAX_POSITIONS = 256


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2 / Qwen byte encoder: every byte maps to a unicode token."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def build_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {token: i for i, token in enumerate(bytes_to_unicode().values())}
    for tok in ("<|endoftext|>", "<pad>"):
        vocab[tok] = len(vocab)
    raw = Tokenizer(BPE(vocab=vocab, merges=[]))
    raw.pre_tokenizer = ByteLevel(add_prefix_space=False)
    raw.decoder = ByteLevelDecoder()
    raw.post_processor = ByteLevelProcessor(trim_offsets=False)
    return PreTrainedTokenizerFast(
        tokenizer_object=raw,
        unk_token="<|endoftext|>",
        pad_token="<pad>",
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        model_max_length=TINY_MAX_POSITIONS,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tok = build_tokenizer()
    config = Qwen2Config(
        vocab_size=len(tok),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=TINY_MAX_POSITIONS,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        tie_word_embeddings=True,
        use_cache=False,
        pad_token_id=tok.pad_token_id,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
    )
    model = Qwen2ForCausalLM(config)
    model.eval()
    tok.save_pretrained(out)
    model.save_pretrained(out)
    print(f"wrote tiny Qwen2 to {out} vocab={len(tok)}")


if __name__ == "__main__":
    main()
