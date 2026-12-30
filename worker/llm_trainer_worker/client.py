"""REST client for the trainer module (stdlib only)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any


class TrainerClient:
    """Calls /api/v1 on a running llm-trainer host."""

    def __init__(
        self,
        base_url: str,
        dataset_id: str = "trainer",
        timeout: float = 60.0,
        token: str = "",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.dataset_id = dataset_id
        self.timeout = timeout
        self.token = token or os.environ.get("LLMTRAINER_WORKER_TOKEN", "")

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        return headers

    def action(self, name: str, payload: dict[str, Any] | None = None) -> Any:
        url = f"{self.base_url}/api/v1/datasets/{self.dataset_id}/actions/{name}"
        body = json.dumps(payload or {}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers=self._headers(),
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"{name} failed HTTP {exc.code}: {detail}") from exc
        if not raw:
            return None
        return json.loads(raw.decode("utf-8"))

    def list_records(self, collection: str) -> list[dict[str, Any]]:
        url = f"{self.base_url}/api/v1/datasets/{self.dataset_id}/collections/{collection}/records"
        req = urllib.request.Request(url, headers=self._headers())
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return list(data.get("records") or [])

    def get_record(self, collection: str, record_id: str) -> dict[str, Any]:
        url = f"{self.base_url}/api/v1/datasets/{self.dataset_id}/collections/{collection}/records/{record_id}"
        req = urllib.request.Request(url, headers=self._headers())
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def next_queued(self) -> dict[str, Any] | None:
        out = self.action("trainer.runs.next_queued", {})
        rec = (out or {}).get("record")
        return rec

    def claim(self, worker_id: str, run_id: str | None = None) -> dict[str, Any] | None:
        payload: dict[str, Any] = {"workerId": worker_id}
        if run_id:
            payload["runId"] = run_id
        out = self.action("trainer.runs.claim", payload)
        if not out or not out.get("claimed"):
            return None
        return out.get("record")

    def report(
        self,
        run_id: str,
        status: str,
        metrics: dict[str, Any] | None = None,
        error: str = "",
        artifact_path: str = "",
        adapter_path: str = "",
        actual_seconds: int = 0,
        quant: str = "gguf_q8_0",
        artifact_sha256: str = "",
        worker_id: str = "",
        lease_token: str = "",
    ) -> Any:
        payload: dict[str, Any] = {
            "runId": run_id,
            "status": status,
            "metrics": metrics or {},
            "quant": quant,
        }
        if artifact_sha256:
            payload["artifactSha256"] = artifact_sha256
        if worker_id:
            payload["workerId"] = worker_id
        if lease_token:
            payload["leaseToken"] = lease_token
        if error:
            payload["error"] = error
        if artifact_path:
            payload["artifactPath"] = artifact_path
        if adapter_path:
            payload["adapterPath"] = adapter_path
        if actual_seconds:
            payload["actualSeconds"] = actual_seconds
        return self.action("trainer.runs.report", payload)
