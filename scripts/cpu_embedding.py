#!/usr/bin/env python3
"""CPU embedding smoke: train MiniLM-L6, trainer-encoded eval vs base, export, bundle.

Promote runs only when the trainer-computed retrieval eval beats the base model.
A miss refuses promote; export and bundle still run. No constructed arenas.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = os.environ.get("LLMTRAINER_BASE", "http://127.0.0.1:18081")
SMOKE_MODEL = (os.environ.get("LLMTRAINER_SMOKE_MODEL") or "").strip()
DS = "trainer"
TRAINING_DS = "godudy-ret-v0"
ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = Path(os.environ.get("LLMTRAINER_DATA", ROOT / "data")) / "artifacts"


def req(method: str, path: str, payload: dict | None = None) -> dict:
    url = BASE + path
    data = None if payload is None else json.dumps(payload).encode()
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    r = urllib.request.Request(url, data=data, method=method, headers=headers)
    with urllib.request.urlopen(r, timeout=300) as resp:
        raw = resp.read()
    return json.loads(raw.decode()) if raw else {}


def action(name: str, payload: dict) -> dict:
    return req("POST", f"/api/v1/datasets/{DS}/actions/{name}", payload)


def wait_run(run_id: str, want: str, timeout: float = 600) -> dict:
    deadline = time.time() + timeout
    last = {}
    while time.time() < deadline:
        rec = req("GET", f"/api/v1/datasets/{DS}/collections/runs/records/{run_id}")
        last = rec.get("data") or rec
        st = str(last.get("status") or "")
        if st == want:
            return rec
        if st in {"failed", "cancelled", "rejected"} and want != st:
            raise SystemExit(f"run {run_id} ended as {st}: {last.get('error')}")
        time.sleep(2)
    raise SystemExit(f"timeout waiting for run {run_id} to become {want}: {last}")


def worker_once() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "worker") + os.pathsep + env.get("PYTHONPATH", "")
    env.pop("LLMTRAINER_STUB", None)
    subprocess.check_call(
        [
            sys.executable, "-m", "llm_trainer_worker",
            "--base-url", BASE, "--dataset", DS, "--once",
            "--artifacts", str(ARTIFACTS),
        ],
        cwd=str(ROOT),
        env=env,
    )


def main() -> None:
    if not SMOKE_MODEL:
        raise SystemExit("LLMTRAINER_SMOKE_MODEL must point at the MiniLM snapshot directory")
    mined = action("trainer.datasets.mine_hard_negatives", {"datasetId": TRAINING_DS, "k": 2, "method": "bm25"})
    assert mined.get("versionId"), mined

    created = action("trainer.runs.create", {
        "type": "embedding",
        "datasetId": TRAINING_DS,
        "recipe": {
            "preset": "smoke",
            "maxSteps": 24,
            "learningRate": 2e-4,
            "baseModel": SMOKE_MODEL,
            "method": "mnrl",
        },
    })
    run_id = created["record"]["id"]
    recipe = (created["record"].get("data") or {}).get("recipe") or {}
    assert recipe.get("method") == "mnrl", recipe
    action("trainer.runs.approve", {"runId": run_id})
    worker_once()
    rec = wait_run(run_id, "succeeded")
    data = rec.get("data") or rec
    model_id = data.get("outputModelId")
    assert model_id, data
    metrics = data.get("metrics") or {}
    assert metrics.get("stub") in (False, None, 0), metrics
    assert "loss" in metrics, metrics

    arena = action("trainer.eval.retrieval", {
        "datasetId": TRAINING_DS,
        "modelId": model_id,
        "split": "validation",
    })
    summary = arena.get("summary") or {}
    assert not summary.get("callerVectors"), summary
    assert not summary.get("callerThreshold"), summary
    assert arena.get("diagnostic") in (False, None, 0), arena
    assert "mrrAt10" in summary or arena.get("metrics"), arena

    promoted = False
    if arena.get("passed"):
        out = action("trainer.models.promote", {"modelId": model_id})
        assert (out.get("record") or {}).get("data", {}).get("promoted") is True, out
        promoted = True
    else:
        try:
            action("trainer.models.promote", {"modelId": model_id})
        except urllib.error.HTTPError as exc:
            if exc.code not in (400, 409, 422):
                raise
        else:
            raise SystemExit("promote must be rejected when retrieval eval does not beat base")
        print("honest miss: candidate did not beat base; promote refused", json.dumps(summary))

    model = req("GET", f"/api/v1/datasets/{DS}/collections/models/records/{model_id}")
    model_data = model.get("data") or model
    artifact = str(model_data.get("artifactPath") or data.get("artifactPath") or "")
    quant = str(model_data.get("quant") or metrics.get("quant") or "")
    assert quant == "gguf_q8_0", {"quant": quant, "metrics": metrics, "model": model_data}
    exported = action("trainer.exports.create", {
        "modelId": model_id,
        "path": artifact,
        "status": "succeeded" if artifact else "failed",
        "format": "gguf_q8_0",
    })
    export_id = exported["record"]["id"]
    assert (exported.get("record") or {}).get("data", {}).get("format") == "gguf_q8_0", exported
    reidx = action("trainer.models.reindex", {
        "modelId": model_id,
        "backend": "pgvector",
        "collection": "godudy_pages",
        "points": [],
    })
    irecipe = reidx.get("recipe") or {}
    assert irecipe.get("quant") == "gguf_q8_0", reidx
    assert irecipe.get("artifactSha256"), reidx
    bundled = action("trainer.bundles.create", {
        "name": "cpu-embedding",
        "modelId": model_id,
        "exportId": export_id,
        "datasetIds": [TRAINING_DS],
    })
    bstatus = (bundled.get("record") or {}).get("data", {}).get("status")
    assert bstatus == "succeeded", bundled
    print("cpu embedding cycle ok", json.dumps({
        "run": run_id, "model": model_id, "export": export_id,
        "passed": arena.get("passed"), "promoted": promoted,
        "artifactSha256": irecipe.get("artifactSha256"),
    }))


if __name__ == "__main__":
    main()
