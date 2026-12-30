# Service level objectives

Planning targets for a single-node sqlite deployment on 8 vCPU / 15 GB RAM.
They are not contractual. Measure before tightening. Postgres in client infra should
meet or beat these for the same dataset size.

## API latency

| Endpoint class | Objective | Notes |
| --- | --- | --- |
| `GET /healthz` | p99 < 20 ms | Liveness only |
| REST CRUD list (one collection, limit 100) | p95 < 200 ms | Warm sqlite, dataset < 50k records |
| REST/MCP `ExecuteAction` (import excluded) | p95 < 300 ms | Approve, claim, report, preview, promote |
| Panel `/admin/api/meta` | p95 < 250 ms | First paint of the Svelte panel |

Fail closed: a timeout is an error, not a partial write. Actions use optimistic versions.

## Import throughput

| Workload | Objective |
| --- | --- |
| Validated JSONL import (provenance pass, sqlite) | >= 1 000 records / second for a 10k-line file |
| Rejected frontier rows | Same order of magnitude; every rejection has a human-readable issue |

Import is two-stage: validate the whole buffer (provenance, consent purpose `llm_training`,
anonymization not `none`, review `approved`, unique record id), then write accepted rows and
publish an immutable dataset version (SHA-256 manifest). Do not write a partial dataset when
the payload is malformed JSON. A run binds to a published version; `trainCount == 0` fails
create rather than training on dummy rows.

## Run state transitions

| Transition | Objective |
| --- | --- |
| `pending_approval` → `queued` after `trainer.runs.approve` | Completes in the same request; p95 < 300 ms |
| `queued` → `running` on `trainer.runs.claim` | Exclusive lease; at most one worker holds a run |
| Lease TTL | 5 minutes; an expired running lease may be stolen |
| `running` → `succeeded` / `failed` on `trainer.runs.report` | Same request; requires matching worker id or lease token |
| Promote | Blocked until `eval.arena` passes the threshold (default 0.7) on human holdout + unseen; stub judge, reference answers, caller-supplied retrieval vectors, and a caller-set threshold never pass. Embedding promote additionally requires a trainer-encoded retrieval eval that beats the base model (recipe `promoteThreshold` or delta 0.01). |

Create never skips `pending_approval`. A $0 CPU smoke run still needs explicit approve.
`trainer.runs.approve`, `trainer.runs.reject`, and `trainer.models.promote` require the
owner-only capability (`schema.write` / RoleAdmin). An MCP agent with RoleWrite can create
and preview but cannot approve its own run.

Production HTTP is fail-closed: OfflinePrincipal is only enabled when `LLMTRAINER_ENV=dev`
and `LLMTRAINER_OFFLINE` is not `0`. `serve` without `LLMTRAINER_OWNER_TOKEN` in production
does not listen. Worker report and claim use a bearer token outside the lab.

## Availability (process)

The binary is a single process. Availability is the host's problem (systemd, k8s).
The worker is a separate process and must survive API restarts by retrying claim.

## What we do not promise

- GPU-hour quotes (estimates are planning figures).
- llama.cpp in CI (`scripts/install-llama-cpp.sh` on cpu-smoke and cpu-embedding) plus convert Python extras (`sentencepiece`, `gguf`, `protobuf` in `worker/requirements-train.txt`). GGUF Q8_0 export fails closed without llama-quantize; embedding smoke skips only when llama.cpp is unavailable, with an explicit reason.
- Multi-region replication.
