#!/usr/bin/env python3
"""Snapshot all-MiniLM-L6-v2 for embedding CPU smoke (llama.cpp GGUF convert).

prajjwal1/bert-tiny and a locally synthesized BERT save a tokenizer.json whose
BPE pre-tokenizer llama.cpp convert_hf_to_gguf.py does not recognize. MiniLM-L6
is a BERT-family SentenceTransformer checkpoint the converter supports.
"""

from __future__ import annotations

import argparse
from pathlib import Path

SMOKE_EMBEDDING_REPO = "sentence-transformers/all-MiniLM-L6-v2"


def snapshot(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit(
            "huggingface_hub is required; pip install -r worker/requirements-train.txt"
        ) from exc
    snapshot_download(repo_id=SMOKE_EMBEDDING_REPO, local_dir=str(out))
    if not (out / "config.json").exists():
        raise SystemExit(f"snapshot of {SMOKE_EMBEDDING_REPO} is missing config.json at {out}")
    print(f"wrote {SMOKE_EMBEDDING_REPO} to {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    snapshot(Path(args.out))


if __name__ == "__main__":
    main()
