"""Poll queued runs, train, report metrics back to the API."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from .client import TrainerClient
from .recipes import recipe_from_run
from .train import dump_items_jsonl, run_training


def run_once(client: TrainerClient, artifacts: Path, worker_id: str | None = None) -> dict[str, Any] | None:
    """Claim one queued run and train it. Returns the report payload, or None if idle."""
    wid = worker_id or os.environ.get("LLMTRAINER_WORKER_ID") or f"worker-{uuid4().hex[:8]}"
    rec = client.claim(wid)
    if not rec:
        return None
    run_id = rec.get("id")
    data = rec.get("data") or {}
    run_type = str(data.get("type") or "sft")
    recipe = recipe_from_run(rec)
    training_ds = str(data.get("datasetId") or "")
    started = time.time()
    out_dir = artifacts / str(run_id)
    try:
        items = client.list_records("dataset_items")
        if training_ds:
            items = [it for it in items if (it.get("data") or {}).get("datasetId") == training_ds]
        jsonl_path = out_dir / "train.jsonl"
        train_ids = data.get("trainRecordIds") or []
        if isinstance(train_ids, str):
            train_ids = []
        n = dump_items_jsonl(items, jsonl_path, run_type, train_ids=[str(x) for x in train_ids] or None)
        if n == 0:
            raise RuntimeError("no train-split records; refusing to train on an empty set")
        metrics = run_training(
            run_type,
            recipe,
            jsonl_path,
            out_dir,
            env_stub=os.environ.get("LLMTRAINER_STUB"),
        )
        elapsed = int(time.time() - started)
        client.report(
            run_id,
            "succeeded",
            metrics={k: v for k, v in metrics.items() if k != "artifactPath"},
            artifact_path=str(metrics.get("artifactPath") or ""),
            actual_seconds=max(elapsed, 1),
            quant=str(metrics.get("quant") or "gguf_q8_0"),
            worker_id=wid,
            lease_token=str(data.get("leaseToken") or rec.get("leaseToken") or ""),
        )
        return {"runId": run_id, "status": "succeeded", "metrics": metrics}
    except Exception as exc:  # noqa: BLE001 — worker must always report failure
        elapsed = int(time.time() - started)
        client.report(
            run_id,
            "failed",
            error=str(exc),
            actual_seconds=max(elapsed, 1),
            worker_id=wid,
            lease_token=str(data.get("leaseToken") or rec.get("leaseToken") or ""),
        )
        return {"runId": run_id, "status": "failed", "error": str(exc)}


def serve_forever(client: TrainerClient, artifacts: Path, poll_seconds: float = 5.0) -> None:
    while True:
        result = run_once(client, artifacts)
        if result is None:
            time.sleep(poll_seconds)
