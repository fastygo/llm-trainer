#!/usr/bin/env python3
"""Write a tiny random BERT checkpoint so embedding CPU smoke does not need Hugging Face Hub."""

from __future__ import annotations

import argparse
from pathlib import Path

from transformers import BertConfig, BertModel, BertTokenizer


def write_vocab(path: Path) -> list[str]:
    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    chars = [chr(c) for c in range(ord("a"), ord("z") + 1)] + [str(d) for d in range(10)]
    extras = [
        "yself", "page", "chat", "godudy", "personal", "network", "weather",
        "guide", "contacts", "invoice", "calendar", "shipping", "warehouse",
        "forecast", "messenger", "ecosystem",
    ]
    vocab = specials + chars + extras
    path.write_text("\n".join(vocab) + "\n", encoding="utf-8")
    return vocab


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    vocab = write_vocab(out / "vocab.txt")
    tok = BertTokenizer(vocab_file=str(out / "vocab.txt"), do_lower_case=True)
    tok.model_max_length = 64
    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
        pad_token_id=tok.pad_token_id,
        hidden_act="gelu",
    )
    model = BertModel(config)
    model.eval()
    tok.save_pretrained(out)
    model.save_pretrained(out)
    print(f"wrote tiny BERT to {out} vocab={len(vocab)}")


if __name__ == "__main__":
    main()
