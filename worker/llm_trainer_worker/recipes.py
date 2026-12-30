"""Recipe helpers. Keep in sync with pkg/trainer/estimate.go SmokeRecipe."""

from __future__ import annotations

import os
from typing import Any

SMOKE_BASE_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
SMOKE_BASE_REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"

SMOKE_RECIPE: dict[str, Any] = {
    "preset": "smoke",
    "baseModel": SMOKE_BASE_MODEL,
    "method": "lora",
    "loraR": 4,
    "loraAlpha": 8,
    "epochs": 1,
    "maxSteps": 3,
    "batchSize": 1,
    "learningRate": 2e-4,
    "maxSeqLen": 64,
    "precision": "fp32",
    "device": "cpu",
    "stub": False,
    "exportQuant": "gguf_q8_0",
    "assistantOnlyLoss": True,
}

SMOKE_EMBEDDING_BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

SMOKE_EMBEDDING_RECIPE: dict[str, Any] = {
    "preset": "smoke",
    "baseModel": SMOKE_EMBEDDING_BASE_MODEL,
    "method": "mnrl",
    "epochs": 1,
    "maxSteps": 24,
    "batchSize": 2,
    "learningRate": 2e-4,
    "maxSeqLen": 64,
    "precision": "fp32",
    "device": "cpu",
    "pooling": "mean",
    "normalize": True,
    "stub": False,
    "exportQuant": "gguf_q8_0",
}


def recipe_from_run(record: dict[str, Any]) -> dict[str, Any]:
    data = record.get("data") or record
    recipe = data.get("recipe") or {}
    if not isinstance(recipe, dict):
        recipe = {}
    run_type = str(data.get("type") or "")
    embedding = run_type == "embedding" or str(recipe.get("method") or "") == "mnrl"
    base = SMOKE_EMBEDDING_RECIPE if embedding else SMOKE_RECIPE
    out = dict(base)
    out.update({k: v for k, v in recipe.items() if v not in (None, "", 0)})
    if recipe.get("stub") is True:
        out["stub"] = True
    if recipe.get("preset") == "smoke":
        for key, value in base.items():
            out.setdefault(key, value)
        override = (os.environ.get("LLMTRAINER_SMOKE_MODEL") or "").strip()
        if override:
            out["baseModel"] = override
        elif not recipe.get("baseModel"):
            out["baseModel"] = SMOKE_EMBEDDING_BASE_MODEL if embedding else SMOKE_BASE_MODEL
    if embedding:
        out.setdefault("method", "mnrl")
        out.setdefault("pooling", "mean")
        if "normalize" not in recipe:
            out["normalize"] = True
        if recipe.get("matryoshkaDims"):
            out["matryoshkaDims"] = list(recipe["matryoshkaDims"])
        if recipe.get("queryPrefix"):
            out["queryPrefix"] = recipe["queryPrefix"]
        if recipe.get("passagePrefix"):
            out["passagePrefix"] = recipe["passagePrefix"]
    return out


def is_stub(recipe: dict[str, Any], env_stub: str | None) -> bool:
    if env_stub in ("1", "true", "yes"):
        return True
    return bool(recipe.get("stub"))
