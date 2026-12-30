# Producer guide (adapter authors)

LLM Trainer accepts **one** JSONL contract: `llm-trainer/v1`. Langfuse,
GigaChat, YSelfMade, a human reviewer, and a spreadsheet export are all
optional producers. They map **into** the contract. They do not replace it.

Read [`docs/contract-v1.md`](contract-v1.md) and the schema at
`contracts/llm-trainer/v1/`. For embedding fine-tunes see
[`docs/retrieval-godudy.md`](retrieval-godudy.md) and
[`docs/embedding-export.md`](embedding-export.md).

## Checklist before a line is importable

1. `"contract": "llm-trainer/v1"`
2. `id` unique in the target dataset
3. `type` in `conversation` | `feedback` | `sft` | `dpo` | `retrieval`
4. `messages` with assistant `generator` on every assistant turn (chat types)
5. DPO: `chosen` and `rejected`, each with assistant `generator`
5b. Retrieval: `query.text` + `query.generator`, `positives[]`; optional `hardNegatives[]`
6. `consent.purposes` contains `llm_training`
7. `anonymization.status` is not `none`
8. `review.status` is `approved` for train-ready lines. `pending` is valid
   on ingest via `trainer.batches.create`; only **accepted** batches publish.
9. `provenance.turns` covers every answer (`messages`, `chosen`, `rejected`)
   with `training_allowed: true` and an allow-listed `model`
10. No frontier generator: claude, gpt/openai, gemini, grok, or unknown names.
    Allow-listed tokens include `mistral`, `gemma`, `muse-glimmer`, `qwen`.

Run `llm-trainer validate file.jsonl` (or MCP `trainer.validate`) **before**
`trainer.import_jsonl`. Validate is offline and does not write records.

## Mapping patterns

### Manual / spreadsheet

Emit one JSON object per line. Prefer ULID ids. Set `source.kind` to
`manual` or `spreadsheet` and a `batchId`.

### Langfuse

Copy DatasetItem fields using Langfuse names (`input`, `expectedOutput`,
`metadata`, `sourceTraceId`, `sourceObservationId`). Copy scores with
`dataType` `NUMERIC|CATEGORICAL|BOOLEAN` and `source` `ANNOTATION|API|EVAL`.
You still must attach `messages`, provenance, consent, anonymization, and
review. `pkg/langfuse.DatasetItem.ContractRecord` fills the Langfuse fields
and then calls `record.ValidateJSON` — incomplete items fail closed.

Langfuse `langfuse.import` still seeds **eval** cases (holdout). Training
data must go through the contract + `import_jsonl`.

### GigaChat

Allowed generator token is `gigachat-4-708` (not the 37B/freemium line).
Set `provenance.turns[].provider` to `cloud_ru` (or the self-hosted host)
and `license` as the owner recorded it.

### YSelfMade / product chat

Set `productArea`, `locale`, and `source.kind` (`chat_history`, `feedback`,
`edit`). Human edits use `generator: "human_edit"`.

### Human as the full judge

A human can be generator and judge. Use `generator: "human"` or
`human_edit`, `scores[].source: "ANNOTATION"`, and `review.by` as the
reviewer id. Autonomous defaults are in
[`docs/adr/ADR-0008-autonomous-mode.md`](adr/ADR-0008-autonomous-mode.md).

## Fail closed

Do not drop unknown fields on the floor in a way that hides them: closed
objects reject extras. Do not rewrite `review.status` from `pending` to
`approved` in the adapter. Batch accept (`trainer.batches.accept`) is the
owner action that marks a batch train-ready. Spend approval is a separate
owner action on runs.
