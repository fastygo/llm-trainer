"""Recipe helpers. Keep in sync with pkg/trainer/estimate.go SmokeRecipe."""

from __future__ import annotations

import os
from typing import Any

SMOKE_BASE_MODEL = "hf-internal-testing/tiny-random-Qwen2ForCausalLM"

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
}


def recipe_from_run(record: dict[str, Any]) -> dict[str, Any]:
    data = record.get("data") or record
    recipe = data.get("recipe") or {}
    if not isinstance(recipe, dict):
        recipe = {}
    out = dict(SMOKE_RECIPE)
    out.update({k: v for k, v in recipe.items() if v not in (None, "", 0)})
    if recipe.get("stub") is True:
        out["stub"] = True
    if recipe.get("preset") == "smoke":
        for key, value in SMOKE_RECIPE.items():
            out.setdefault(key, value)
        override = (os.environ.get("LLMTRAINER_SMOKE_MODEL") or "").strip()
        if override:
            out["baseModel"] = override
        elif not recipe.get("baseModel"):
            out["baseModel"] = SMOKE_BASE_MODEL
    return out


def is_stub(recipe: dict[str, Any], env_stub: str | None) -> bool:
    if env_stub in ("1", "true", "yes"):
        return True
    return bool(recipe.get("stub"))
