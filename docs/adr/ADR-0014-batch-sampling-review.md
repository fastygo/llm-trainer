# ADR-0014: Batch sampling review

Status: accepted
Date: 2026-12-30

## Context

Full per-example human review does not scale to 12k–48k examples. The owner
still needs a fail-closed train set: only accepted batches may enter a
dataset version.

## Decision

1. Relax `review.status` from const `approved` to an enum so pending ingest
   validates. Train-ready remains `approved`.
2. `review_batches` is a managed collection. Judge scores every item;
   defects auto-reject; low confidence is disputed.
3. Owner queue = seeded 5–10% of judge-passed items ∪ all disputed items.
4. Batch verdict: sampled error rate > threshold → `needs_rework`. Else
   owner-only accept marks remaining judge-passed items approved and
   publishes a version.
5. `trainer.import_jsonl` of already-approved records with no `batchId`
   still versions (legacy path). Pending records never enter a version
   until a batch is accepted.

## Consequences

- Conformance goldens: pending review is valid; unknown status is invalid.
- CPU smoke is unchanged (still imports pre-approved fixtures).
