"""Poll queued runs, train, report metrics back to the API."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from .client import TrainerClient
from .recipes import recipe_from_run
from .train import dump_items_jsonl, merge_lora_to_q8, run_training


class RunCancelled(RuntimeError):
    """The owner cancelled the run while the worker still held the lease."""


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
    lease_token = str(data.get("leaseToken") or rec.get("leaseToken") or "")
    started = time.time()
    out_dir = artifacts / str(run_id)
    cancel = threading.Event()
    hb_stop = threading.Event()

    def _heartbeat() -> None:
        while not hb_stop.wait(20):
            try:
                live = client.get_record("runs", str(run_id))
                status = str((live.get("data") or live).get("status") or "")
                if status == "cancelled":
                    cancel.set()
                    return
                client.report(
                    str(run_id),
                    "running",
                    worker_id=wid,
                    lease_token=lease_token,
                )
            except Exception:  # noqa: BLE001 — heartbeat must not kill training
                live_status = _peek_status(client, str(run_id))
                if live_status == "cancelled":
                    cancel.set()
                    return

    hb = threading.Thread(target=_heartbeat, name="lease-heartbeat", daemon=True)
    hb.start()
    try:
        if _peek_status(client, str(run_id)) == "cancelled":
            raise RunCancelled("run cancelled")
        if run_type == "merge":
            from_adapter = _adapter_from_run(client, recipe)
            if from_adapter is None:
                raise RuntimeError("merge requires a saved adapter path (fromAdapterId)")
            metrics = merge_lora_to_q8(
                recipe, from_adapter, out_dir, env_stub=os.environ.get("LLMTRAINER_STUB"),
            )
            elapsed = int(time.time() - started)
            client.report(
                run_id,
                "succeeded",
                metrics={k: v for k, v in metrics.items() if k not in ("artifactPath", "adapterPath")},
                artifact_path=str(metrics.get("artifactPath") or ""),
                adapter_path=str(metrics.get("adapterPath") or ""),
                actual_seconds=max(elapsed, 1),
                quant=str(metrics.get("quant") or "gguf_q8_0"),
                artifact_sha256=str(metrics.get("artifactSha256") or ""),
                worker_id=wid,
                lease_token=lease_token,
            )
            return {"runId": run_id, "status": "succeeded", "metrics": metrics}
        items = client.list_records("dataset_items")
        if training_ds:
            items = [it for it in items if (it.get("data") or {}).get("datasetId") == training_ds]
        jsonl_path = out_dir / "train.jsonl"
        val_path = out_dir / "val.jsonl"
        train_ids = data.get("trainRecordIds") or []
        if isinstance(train_ids, str):
            train_ids = []
        n = dump_items_jsonl(
            items, jsonl_path, run_type,
            train_ids=[str(x) for x in train_ids] or None,
            split="train",
        )
        dump_items_jsonl(items, val_path, run_type, split="validation")
        if n == 0:
            raise RuntimeError("no train-split records; refusing to train on an empty set")
        from_adapter = _adapter_from_run(client, recipe)
        metrics = run_training(
            run_type,
            recipe,
            jsonl_path,
            out_dir,
            env_stub=os.environ.get("LLMTRAINER_STUB"),
            val_jsonl_path=val_path,
            from_adapter=from_adapter,
            cancel_event=cancel,
        )
        if cancel.is_set():
            raise RunCancelled("run cancelled")
        elapsed = int(time.time() - started)
        client.report(
            run_id,
            "succeeded",
            metrics={k: v for k, v in metrics.items() if k not in ("artifactPath", "adapterPath")},
            artifact_path=str(metrics.get("artifactPath") or ""),
            adapter_path=str(metrics.get("adapterPath") or ""),
            actual_seconds=max(elapsed, 1),
            quant=str(metrics.get("quant") or "gguf_q8_0"),
            artifact_sha256=str(metrics.get("artifactSha256") or ""),
            worker_id=wid,
            lease_token=lease_token,
        )
        return {"runId": run_id, "status": "succeeded", "metrics": metrics}
    except RunCancelled as exc:
        elapsed = int(time.time() - started)
        try:
            client.report(
                run_id, "failed", error=str(exc), actual_seconds=max(elapsed, 1),
                worker_id=wid, lease_token=lease_token,
            )
        except Exception:  # noqa: BLE001 — run is already cancelled
            pass
        return {"runId": run_id, "status": "cancelled", "error": str(exc)}
    except Exception as exc:  # noqa: BLE001 — worker must always report failure
        elapsed = int(time.time() - started)
        client.report(
            run_id,
            "failed",
            error=str(exc),
            actual_seconds=max(elapsed, 1),
            worker_id=wid,
            lease_token=lease_token,
        )
        return {"runId": run_id, "status": "failed", "error": str(exc)}
    finally:
        hb_stop.set()


def _peek_status(client: TrainerClient, run_id: str) -> str:
    try:
        live = client.get_record("runs", run_id)
        return str((live.get("data") or live).get("status") or "")
    except Exception:  # noqa: BLE001
        return ""


def _adapter_from_run(client: TrainerClient, recipe: dict[str, Any]) -> Path | None:
    aid = str(recipe.get("fromAdapterId") or "")
    if aid:
        rec = client.get_record("adapters", aid)
        data = rec.get("data") or rec
        path = str(data.get("adapterPath") or "")
        if path:
            p = Path(path)
            if p.exists():
                return p
    from_id = str(recipe.get("fromRunId") or "")
    if not from_id:
        return None
    rec = client.get_record("runs", from_id)
    data = rec.get("data") or rec
    path = str(data.get("adapterPath") or "")
    if not path:
        metrics = data.get("metrics") or {}
        if isinstance(metrics, dict):
            path = str(metrics.get("adapterPath") or "")
    if not path:
        return None
    p = Path(path)
    return p if p.exists() else None


def serve_forever(client: TrainerClient, artifacts: Path, poll_seconds: float = 5.0) -> None:
    while True:
        result = run_once(client, artifacts)
        if result is None:
            time.sleep(poll_seconds)
