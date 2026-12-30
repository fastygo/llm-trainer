"""Encode texts with a local sentence-transformers checkpoint (eval-only).

Reads JSON from stdin: {"model": "<path>", "items": [{"id": "...", "text": "..."}]}.
Writes JSON to stdout: {"vectors": {"id": [floats...]}}.
Used by the trainer's retrieval eval; callers cannot inject these vectors
into a promotable arena.
"""

from __future__ import annotations

import json
import sys
from typing import Any


def encode_items(model_path: str, items: list[dict[str, Any]]) -> dict[str, list[float]]:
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
