# ADR-0009: Retrieval records stay on llm-trainer/v1

Status: accepted
Date: 2026-12-30

## Context

Embedding fine-tuning needs a JSONL record for (query, positives, optional
hard negatives). `docs/versioning.md` says additive optional fields stay on
v1; a new required field or a changed meaning is v2. A `v1.1` contract id
was considered so producers could opt in.

Existing conversation/feedback/sft/dpo goldens must keep validating.

## Decision

1. Keep `"contract": "llm-trainer/v1"`. Do **not** introduce `llm-trainer/v1.1`.
2. Add a fifth `oneOf` branch, `type: "retrieval"`. Existing types are
   unchanged (`additionalProperties: false` on each closed object).
3. Retrieval required fields: `query` (`text` + `generator`), `positives[]`
   (`text`, optional `sourceId`), plus the same consent / anonymization /
   review / provenance gates as every other type.
4. Synthetic queries are answers: `query.generator` is required and goes
   through the provenance allow-list and frontier ban.
5. Langfuse mapping: `query.text` → `input`, first positive text →
   `expectedOutput`, optional `sourceTraceId` / scores unchanged.

A new record type in `oneOf` is an additive v1 patch: old lines still
validate; unknown `type` values are still rejected.

## Consequences

- Producers that do not emit retrieval records need no migration.
- `SHA256SUMS` changes because `record.schema.json` grew; existing four
  type goldens stay valid.
- v2 remains reserved for breaking changes (removed fields, new required
  fields on existing types).
