#!/usr/bin/env python3
"""Snapshot HuggingFaceTB/SmolLM2-135M-Instruct for generation CPU smoke.

hf-internal-testing/tiny-random-Qwen2ForCausalLM has no tokenizer.model and a
BPE pre-tokenizer llama.cpp convert_hf_to_gguf.py does not recognize.
SmolLM2-135M-Instruct is Apache-2.0, LlamaForCausalLM, and converts to GGUF Q8_0.
"""

from __future__ import annotations

import argparse
from pathlib import Path

SMOKE_GENERATION_REPO = "HuggingFaceTB/SmolLM2-135M-Instruct"
# Pinned so CI and local snapshots stay byte-stable. llama.cpp maps this
# tokenizer to ggml.pre = "smollm".
SMOKE_GENERATION_REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"

REQUIRED = ("config.json", "model.safetensors", "tokenizer.json")


def snapshot(out: Path, revision: str = SMOKE_GENERATION_REVISION) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if all((out / name).is_file() for name in REQUIRED):
        print(f"reusing {SMOKE_GENERATION_REPO}@{revision} at {out}")
        return
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit(
            "huggingface_hub is required; pip install -r worker/requirements-train.txt"
        ) from exc
    snapshot_download(
        repo_id=SMOKE_GENERATION_REPO,
        revision=revision,
        local_dir=str(out),
    )
    missing = [name for name in REQUIRED if not (out / name).is_file()]
    if missing:
        raise SystemExit(
            f"snapshot of {SMOKE_GENERATION_REPO}@{revision} is missing {missing} at {out}"
        )
    print(f"wrote {SMOKE_GENERATION_REPO}@{revision} to {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--revision", default=SMOKE_GENERATION_REVISION)
    args = parser.parse_args()
    snapshot(Path(args.out), revision=args.revision)


if __name__ == "__main__":
    main()
