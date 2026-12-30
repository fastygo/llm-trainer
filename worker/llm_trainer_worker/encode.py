"""Encode texts with a local checkpoint (eval-only).

Reads JSON from stdin: {"model": "<path>", "items": [{"id": "...", "text": "..."}]}.
Writes JSON to stdout: {"vectors": {"id": [floats...]}}.

GGUF Q8_0 files are encoded with llama.cpp embedding mode (the serving artifact).
Sentence-transformers directories are used for the FP32/BF16 vs Q8_0 delta.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from .export import find_llama_embedding, llama_cpp_unavailable_reason


def _is_gguf(path: str) -> bool:
    p = Path(path)
    if p.suffix.lower() == ".gguf":
        return True
    if p.is_file():
        try:
            with p.open("rb") as f:
                return f.read(4) == b"GGUF"
        except OSError:
            return False
    return False


def encode_gguf(model_path: str, items: list[dict[str, Any]]) -> dict[str, list[float]]:
    why = llama_cpp_unavailable_reason()
    llama = os.environ.get("LLAMA_CPP_DIR", "")
    binary = find_llama_embedding(llama) if llama else None
    if why or binary is None:
        raise RuntimeError(
            (why or "llama.cpp embedding binary not found")
            + "; cannot encode Q8_0 GGUF. Install with scripts/install-llama-cpp.sh "
            "(skip only when llama.cpp is unavailable)."
        )
    out: dict[str, list[float]] = {}
    for it in items:
        vid = str(it.get("id") or "")
        text = str(it.get("text") or "")
        if not vid:
            continue
        cmd = [
            str(binary), "-m", model_path, "-p", text,
            "--pooling", "mean", "--embd-normalize", "1",
            "--embd-output-format", "json",
        ]
        if binary.name == "llama-cli":
            cmd.append("--embedding")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"llama.cpp embedding failed for {vid}: {proc.stderr.strip() or proc.stdout.strip()}"
            )
        vec = _parse_embedding_json(proc.stdout)
        out[vid] = vec
    return out


def _parse_embedding_json(stdout: str) -> list[float]:
    text = stdout.strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start = text.rfind("[")
        end = text.rfind("]")
        if start < 0 or end <= start:
            raise RuntimeError("llama.cpp embedding output is not JSON") from None
        data = json.loads(text[start : end + 1])
    if isinstance(data, dict):
        data = data.get("embedding") or data.get("data") or data.get("vector") or data
    if isinstance(data, list) and data and isinstance(data[0], dict):
        data = data[0].get("embedding") or data[0].get("vector")
    if isinstance(data, list) and data and isinstance(data[0], list):
        data = data[0]
    if not isinstance(data, list) or not data:
        raise RuntimeError("llama.cpp embedding output missing vector")
    return [float(x) for x in data]


def encode_st(model_path: str, items: list[dict[str, Any]]) -> dict[str, list[float]]:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_path)
    texts = [str(it.get("text") or "") for it in items]
    ids = [str(it.get("id") or "") for it in items]
    if not texts:
        return {}
    vecs = model.encode(texts, normalize_embeddings=True)
    out: dict[str, list[float]] = {}
    for i, vid in enumerate(ids):
        if not vid:
            continue
        row = vecs[i]
        out[vid] = [float(x) for x in row.tolist()]
    return out


def encode_items(model_path: str, items: list[dict[str, Any]]) -> dict[str, list[float]]:
    if _is_gguf(model_path):
        return encode_gguf(model_path, items)
    return encode_st(model_path, items)


def main() -> None:
    payload = json.load(sys.stdin)
    model = str(payload.get("model") or "")
    items = payload.get("items") or []
    if not model:
        raise SystemExit("model is required")
    if not isinstance(items, list):
        raise SystemExit("items must be a list")
    vectors = encode_items(model, items)
    json.dump({"vectors": vectors}, sys.stdout)


if __name__ == "__main__":
    main()
