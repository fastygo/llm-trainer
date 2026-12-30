#!/usr/bin/env python3
"""End-to-end CPU cycle: SFT adapter, eval, merge Q8_0, DPO continue, eval, merge, promote."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = os.environ.get("LLMTRAINER_BASE", "http://127.0.0.1:18080")
SMOKE_MODEL = (os.environ.get("LLMTRAINER_SMOKE_MODEL") or "").strip()
DS = "trainer"
TRAINING_DS = "godudy-ds-v0"
ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = Path(os.environ.get("LLMTRAINER_DATA", ROOT / "data")) / "artifacts"


def req(method: str, path: str, payload: dict | None = None) -> dict:
    url = BASE + path
    data = None if payload is None else json.dumps(payload).encode()
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    r = urllib.request.Request(url, data=data, method=method, headers=headers)
    with urllib.request.urlopen(r, timeout=120) as resp:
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


def smoke_recipe(**extra: object) -> dict:
    recipe = {"preset": "smoke", "maxSteps": 3, "maxSeqLen": 64, **extra}
    if SMOKE_MODEL:
        recipe["baseModel"] = SMOKE_MODEL
    return recipe


def main() -> None:
    sft = action("trainer.runs.create", {
        "type": "sft",
        "datasetId": TRAINING_DS,
        "recipe": smoke_recipe(),
    })
    sft_id = sft["record"]["id"]
    recipe = (sft["record"].get("data") or {}).get("recipe") or {}
    assert recipe.get("maxSteps") == 3, recipe
    action("trainer.runs.approve", {"runId": sft_id})
    worker_once()
    sft_rec = wait_run(sft_id, "succeeded")
    sft_data = sft_rec.get("data") or sft_rec
    model_id = sft_data.get("outputModelId")
    adapter_id = sft_data.get("outputAdapterId")
    assert model_id, sft_data
    assert adapter_id, sft_data
    metrics = sft_data.get("metrics") or {}
    assert metrics.get("stub") in (False, None, 0), metrics
    assert "loss" in metrics, metrics
    assert float(metrics["loss"]) > 0, metrics
    assert metrics.get("merged") in (False, None, 0), metrics

    suite = req("POST", f"/api/v1/datasets/{DS}/collections/eval_suites/records", {
        "id": "cpu-cycle",
        "data": {"name": "cpu-cycle", "status": "active"},
    })
    suite_id = suite.get("id") or "cpu-cycle"
    for split, cid in (("holdout_eval", "cpu-h"), ("unseen", "cpu-u")):
        req("POST", f"/api/v1/datasets/{DS}/collections/eval_cases/records", {
            "id": cid,
            "data": {
                "suiteId": suite_id,
                "input": "What is YSELF?",
                "expected": "A personal page.",
                "axis": "clarity",
                "split": split,
            },
        })
    action("trainer.eval.human_score", {"caseId": "cpu-h", "value": 0.9, "explanation": "cpu-cycle holdout"})
    action("trainer.eval.human_score", {"caseId": "cpu-u", "value": 0.9, "explanation": "cpu-cycle unseen"})

    def eval_merge(aid: str) -> None:
        ev = action("trainer.adapters.eval", {"adapterId": aid, "suiteId": suite_id})
        assert ev.get("passed") is True, ev
        merged = action("trainer.adapters.merge", {"adapterId": aid})
        merge_run = merged.get("mergeRunId")
        if merge_run:
            worker_once()
            wait_run(merge_run, "succeeded")

    eval_merge(adapter_id)

    cont = action("trainer.adapters.continue", {"adapterId": adapter_id, "type": "dpo"})
    dpo_id = cont["record"]["id"]
    action("trainer.runs.approve", {"runId": dpo_id})
    worker_once()
    dpo_rec = wait_run(dpo_id, "succeeded")
    dpo_data = dpo_rec.get("data") or dpo_rec
    dpo_adapter = dpo_data.get("outputAdapterId")
    dpo_model = dpo_data.get("outputModelId")
    assert dpo_adapter and dpo_model, dpo_data
    eval_merge(dpo_adapter)
    model_id = dpo_model

    promoted = action("trainer.models.promote", {"modelId": model_id})
    assert (promoted.get("record") or {}).get("data", {}).get("promoted") is True, promoted
    model = req("GET", f"/api/v1/datasets/{DS}/collections/models/records/{model_id}")
    model_data = model.get("data") or model
    artifact = str(model_data.get("artifactPath") or sft_data.get("artifactPath") or "")
    export_status = "succeeded" if artifact else "failed"
    exported = action("trainer.exports.create", {
        "modelId": model_id,
        "path": artifact,
        "status": export_status,
    })
    export_id = exported["record"]["id"]
    bundled = action("trainer.bundles.create", {
        "name": "cpu-cycle",
        "modelId": model_id,
        "exportId": export_id,
        "datasetIds": [TRAINING_DS],
        "evalSuiteId": suite_id,
    })
    assert (bundled.get("record") or {}).get("data", {}).get("status") == "succeeded", bundled
    print("cpu cycle ok", json.dumps({"sft": sft_id, "dpo": dpo_id, "model": model_id, "export": export_id}))


if __name__ == "__main__":
    main()
