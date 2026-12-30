# Batch sampling review

A 12k–48k dataset cannot be reviewed example-by-example. Import or generation
produces a **batch**. A judge (catalog role `judge`; stub/human/GigaChat)
pre-scores every item. Clear defects are auto-rejected. Low-confidence items
are **disputed**. A seeded 5–10% sample of judge-passed items **plus every
disputed item** goes to the owner queue.

REST = MCP = CLI = UI. See [docs/parity-matrix.md](parity-matrix.md) and
[ADR-0014](adr/ADR-0014-batch-sampling-review.md).

## Actions

- `trainer.batches.create` — ingest JSONL (`review.status` may be `pending`),
  score, sample. Does **not** publish a train version.
- `trainer.batches.queue` — sampled items still missing a human verdict.
- `trainer.batches.review` — owner `accept` / `reject` on one sampled item.
- `trainer.batches.accept` — **owner-only**. If sampled error rate exceeds
  `errorThreshold` (default 5%) the batch is `needs_rework`. Otherwise
  judge-passed items become `approved` and a dataset version is published.
- `trainer.batches.return` — **owner-only** `needs_rework` without accepting.
- `trainer.batches.calibration` — agreement between judge and owner on the
  sample. Human-only holdout eval is unchanged.

## Contract

`review` on `llm-trainer/v1` records: `status` is
`pending` | `approved` | `rejected` | `needs_rework` | `disputed`. Optional
`by`, `batchId`, `sampled`, `judgeScore`, `judgeModel`.

Dataset versions include **only** `approved` items. Items that carry a
`batchId` also require that batch to be `accepted`. Legacy approved items
with no batch still version.

## Defaults

| Knob | Default | Bounds |
| --- | --- | --- |
| `sampleRate` | 0.10 | 0.05–0.10 |
| `errorThreshold` | 0.05 | — |
| `seed` | 1 | reproducible SHA-256 rank |
