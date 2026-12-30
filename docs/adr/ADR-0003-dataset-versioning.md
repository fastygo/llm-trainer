# ADR-0003: Immutable dataset versions

Status: accepted
Date: 2026-12-30

## Context

A training run must be reproducible. Import is append-only, so the set of records that a run
trained on can change if a later import lands before the worker claims the job. Review of main
at 533752f required an immutable dataset version with a manifest and hash, and that a run bind
to a version. Record ids must be unique within a dataset.

## Decision

1. Collection `dataset_versions` is managed (no generic CRUD). `trainer.import_jsonl` publishes a
   new version after it accepts at least one row. `trainer.datasets.publish` freezes the current
   items on demand.
2. The version stores `hash` (SHA-256 of a canonical `{recordId, type, split}` snapshot), a
   manifest (`recordIds`, `trainIds`, split counts), `itemCount`, `trainCount`, and `frozenAt`.
3. `trainer.runs.create` requires a known dataset and a published version (explicit
   `datasetVersionId` or the dataset's `latestVersionId`). The run stores `datasetVersionId`,
   `datasetVersionHash`, and `trainRecordIds`. Creating a run against a missing dataset or a
   version with `trainCount == 0` fails closed.
4. Record id uniqueness is enforced per dataset on import (in-batch and against existing items).
5. Only the `train` split is written into the worker JSONL. Validation, test, and holdout rows
   may exist on the dataset; they never become training tokens. An empty train set fails the run
   instead of substituting dummy `hi` / `hello` rows.

## Consequences

- Re-import of the same record id is a rejected row with a human-readable reason, not a silent
  overwrite.
- Workers filter by `trainRecordIds` when the run carries them so a later import cannot enlarge
  a bound version.
- SLOs: publish is an `ExecuteAction` and shares the p95 < 300 ms budget for typical datasets;
  a 10k-row import still targets >= 1 000 records / second including the hash.
