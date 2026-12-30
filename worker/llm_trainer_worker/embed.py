"""Embedding fine-tune: sentence-transformers MNRL + optional MatryoshkaLoss.

Fine-tunes an open embedding checkpoint. Never trains from scratch.
Hard negatives in the JSONL (if present) are extra MNRL negatives; in-batch
negatives always apply. Validation split drives early stopping when present.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_retrieval_rows(path: Path, recipe: dict[str, Any] | None = None) -> list[dict[str, str]]:
    """Parse llm-trainer/v1 retrieval JSONL into MNRL rows (anchor/positive/negative_N)."""
    recipe = recipe or {}
    q_pref = str(recipe.get("queryPrefix") or "")
    p_pref = str(recipe.get("passagePrefix") or "")
    rows: list[dict[str, str]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        query = rec.get("query") or {}
        qtext = str(query.get("text") or "") if isinstance(query, dict) else str(query or "")
        positives = rec.get("positives") or []
        negs = rec.get("hardNegatives") or []
        if not qtext.strip() or not positives:
            continue
        for pos in positives:
            ptext = str(pos.get("text") or "") if isinstance(pos, dict) else str(pos or "")
            if not ptext.strip():
                continue
            row = {"anchor": q_pref + qtext, "positive": p_pref + ptext}
            for i, neg in enumerate(negs, start=1):
                ntext = str(neg.get("text") or "") if isinstance(neg, dict) else str(neg or "")
                if ntext.strip():
                    row[f"negative_{i}"] = p_pref + ntext
            rows.append(row)
    return _uniform_negatives(rows)


def _uniform_negatives(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Every row must have the same negative_N keys (HF datasets + MNRL)."""
    if not rows:
        return rows
    counts = []
    for row in rows:
        n = 0
        while f"negative_{n + 1}" in row:
            n += 1
        counts.append(n)
    keep = min(counts)
    out: list[dict[str, str]] = []
    for row in rows:
        u = {"anchor": row["anchor"], "positive": row["positive"]}
        for i in range(1, keep + 1):
            u[f"negative_{i}"] = row[f"negative_{i}"]
        out.append(u)
    return out


def train_embedding(
    recipe: dict[str, Any],
    jsonl_path: Path,
    out_dir: Path,
    val_jsonl_path: Path | None = None,
    cancel_event: Any = None,
) -> dict[str, Any]:
    """Fine-tune with MultipleNegativesRankingLoss. Returns real trainer metrics."""
    try:
        from datasets import Dataset
        from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
        from sentence_transformers.losses import MatryoshkaLoss, MultipleNegativesRankingLoss
        from transformers import TrainerCallback
    except ImportError as exc:
        raise RuntimeError(
            "embedding extras are not installed; pip install -r worker/requirements-train.txt "
            "or set LLMTRAINER_STUB=1 for the CPU stub"
        ) from exc

    rows = load_retrieval_rows(jsonl_path, recipe)
    if not rows:
        raise RuntimeError("no train-split records; refusing to train on an empty set")

    base = str(recipe.get("baseModel") or "")
    if not base:
        raise RuntimeError("recipe.baseModel is required (fine-tune an open embedding model, never from scratch)")
    max_steps = int(recipe.get("maxSteps") or 3)
    lr = float(recipe.get("learningRate") or 2e-5)
    bs = int(recipe.get("batchSize") or 2)
    seed = int(recipe.get("seed") or 42)
    dims = [int(x) for x in (recipe.get("matryoshkaDims") or []) if int(x) > 0]

    model = SentenceTransformer(base)
    loss: Any = MultipleNegativesRankingLoss(model)
    if dims:
        loss = MatryoshkaLoss(model, loss, dims)

    train_ds = Dataset.from_list(rows)
    eval_ds = None
    if val_jsonl_path and val_jsonl_path.exists() and val_jsonl_path.read_text(encoding="utf-8").strip():
        val_rows = load_retrieval_rows(val_jsonl_path, recipe)
        if val_rows:
            eval_ds = Dataset.from_list(val_rows)

    adapter_dir = out_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)

    callbacks: list[Any] = []
    if cancel_event is not None:

        class _Cancel(TrainerCallback):  # type: ignore[misc]
            def on_step_end(self, args, state, control, **kwargs):  # noqa: ANN001, ANN003
                if cancel_event.is_set():
                    control.should_training_stop = True
                    raise RuntimeError("run cancelled")
                return control

        callbacks.append(_Cancel())

    eval_kwargs: dict[str, Any] = {}
    if eval_ds is not None:
        eval_kwargs = {
            "eval_strategy": "steps",
            "eval_steps": 1,
            "load_best_model_at_end": True,
            "metric_for_best_model": "eval_loss",
            "greater_is_better": False,
            "save_strategy": "steps",
            "save_steps": 1,
            "save_total_limit": 1,
        }

    args = SentenceTransformerTrainingArguments(
        output_dir=str(adapter_dir),
        max_steps=max_steps,
        per_device_train_batch_size=max(1, bs),
        learning_rate=lr,
        logging_steps=1,
        save_strategy=eval_kwargs.get("save_strategy", "no"),
        report_to=[],
        fp16=False,
        bf16=False,
        seed=seed,
        data_seed=seed,
        **{k: v for k, v in eval_kwargs.items() if k != "save_strategy"},
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        loss=loss,
        callbacks=callbacks or None,
    )
    trainer.train()
    model.save(str(adapter_dir))
    from .train import _metrics_from_trainer
    from .export import (
        ONNX_SECONDARY,
        convert_to_gguf_q8_0,
        export_embedding_onnx,
        sha256_file,
    )

    metrics = _metrics_from_trainer(trainer, max_steps)
    gguf_path = out_dir / "model.gguf"
    try:
        convert_to_gguf_q8_0(adapter_dir, gguf_path)
        metrics["artifactPath"] = str(gguf_path)
        metrics["quant"] = "gguf_q8_0"
        metrics["artifactSha256"] = sha256_file(gguf_path)
    except RuntimeError as exc:
        metrics["artifactPath"] = str(adapter_dir)
        metrics["quant"] = "fp32"
        metrics["exportError"] = str(exc)
    onnx_path = out_dir / "model.onnx"
    try:
        onnx_path = export_embedding_onnx(adapter_dir, onnx_path)
        metrics["onnxPath"] = str(onnx_path)
        metrics["onnx"] = ONNX_SECONDARY
    except Exception as exc:  # noqa: BLE001 — ONNX is secondary
        metrics["onnxError"] = str(exc)
    metrics.update({
        "stub": False,
        "adapterPath": str(adapter_dir),
        "method": "mnrl",
    })
    if dims:
        metrics["matryoshkaDims"] = dims
    return metrics
