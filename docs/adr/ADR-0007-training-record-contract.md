# ADR-0007: One versioned JSONL training-record contract

Status: accepted
Date: 2026-12-30

## Context

LLM Trainer must run autonomously. Langfuse, GigaChat, and YSelfMade are
optional. A human can be the full judge. The only hard dependency is a
shared training-record format any source can produce. Earlier testdata used
`schema_version: 1.0` and snake_case fields. Langfuse's public model uses
camelCase (`expectedOutput`, `sourceTraceId`, score `dataType` / `source`).

Mandatory consent, anonymization, and review used to live in Go helpers
(`pkg/record/gates.go`). That duplicated rules adapters could theoretically
skip if they wrote collections directly.

## Decision

1. One contract id: `"contract": "llm-trainer/v1"`. Missing or unknown
   values are rejected.
2. JSON Schema Draft 2020-12 under `contracts/llm-trainer/v1/` is the
   source of truth for the four record types. SHA-256 pins the files. Go
   validation loads the embedded schema.
3. Mandatory gates live in that schema: consent purpose `llm_training`,
   anonymization not `none`, review `approved`. Provenance allow-list and
   the frontier ban stay in `pkg/provenance` (substring matching).
4. Field names follow Langfuse where they fit. SFT/DPO (`messages`,
   `chosen`, `rejected`) and training gates are the only extensions.
5. Adapters map into JSONL and call `record.ValidateJSON`. They do not
   write `dataset_items` except through `trainer.import_jsonl`.
6. Strict JSON: duplicate keys and unknown properties on closed objects
   fail, same idea as smarty-cab/entity v3.

## Consequences

- Existing testdata migrates `schema_version` → `contract` and snake_case
  → camelCase (`productArea`, `createdAt`, `textVersion`, `batchId`).
- `llm-trainer validate` (CLI, REST, MCP) is the producer self-check.
- v2 is a new directory, not an in-place edit (`docs/versioning.md`).
