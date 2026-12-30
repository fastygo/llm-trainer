# llm-trainer/v1 contract reference

Single source of truth: [`contracts/llm-trainer/v1/record.schema.json`](../contracts/llm-trainer/v1/record.schema.json)
(JSON Schema Draft 2020-12), pinned by `SHA256SUMS`. Go import and
`llm-trainer validate` load those files. They do not keep a parallel
hand-written copy of field rules.

Every JSONL line is one record. Required envelope:

```json
{ "contract": "llm-trainer/v1", "id": "...", "type": "sft", ... }
```

`contract` must be exactly `llm-trainer/v1`. Missing or unknown values are
rejected. `type` is one of `conversation`, `feedback`, `sft`, `dpo`,
`retrieval`.

Closed objects use `additionalProperties: false`. Duplicate keys are rejected
(strict JSON, same boundary as smarty-cab/entity v3).

## Mandatory gates (in the contract, not in adapters)

| Field | Rule |
| --- | --- |
| `consent.purposes` | array that **contains** `llm_training` |
| `anonymization.status` | required, must **not** be `none` |
| `review.status` | `pending` \| `approved` \| `rejected` \| `needs_rework` \| `disputed`. Dataset versions include only **approved** items from **accepted** batches (legacy approved items with no `batchId` still version). |
| `provenance.turns` | non-empty; each turn has `training_allowed: true` |
| assistant `generator` | required on every assistant message, including DPO `chosen` and `rejected` |
| `query.generator` | required on retrieval records (synthetic queries count as answers) |

Provenance allow-list and the frontier ban (claude / gpt / openai / gemini / grok
and unknown generators) run in Go after schema success. Substring matching is
not expressed in JSON Schema. Adapters (Langfuse, GigaChat, YSelfMade, manual)
only map into this envelope. They cannot skip validation.

## Fields

Langfuse public names are reused as camelCase. Training-only extensions are
`type`, `messages`, `chosen`, `rejected`, `query`, `positives`,
`hardNegatives`, `provenance`, `consent`, `anonymization`, `review`,
`split`, `signal`, `source`.

| Field | Types | Required | Meaning |
| --- | --- | --- | --- |
| `contract` | all | yes | `llm-trainer/v1` |
| `id` | all | yes | Stable record id (ULID recommended) |
| `type` | all | yes | `conversation` \| `feedback` \| `sft` \| `dpo` \| `retrieval` |
| `messages` | chat types | yes (except retrieval) | Chat turns (`role`, `content`, assistant `generator`) |
| `chosen` | dpo | yes | Preferred assistant turns |
| `rejected` | dpo | yes | Rejected assistant turns |
| `query` | retrieval | yes | `{text, generator}` — generator required (synthetic queries are answers) |
| `positives` | retrieval | yes | Passages `{text, sourceId?}` |
| `hardNegatives` | retrieval | no | Hard-negative passages |
| `input` | all | no | Langfuse dataset item input (any JSON) |
| `expectedOutput` | all | no | Langfuse dataset item expected output |
| `metadata` | all | no | Langfuse dataset item metadata object |
| `sourceTraceId` | all | no | Langfuse `sourceTraceId` |
| `sourceObservationId` | all | no | Langfuse `sourceObservationId` |
| `sessionId` | all | no | Langfuse session id |
| `observation` | all | no | Generation `input` / `output` / `model` / `type` |
| `scores` | all | no | Langfuse scores (see below) |
| `scoreConfigs` | all | no | Langfuse score configs |
| `context` | all | no | RAG / retrieval snippets |
| `signal` | all | no | Feedback kind / strength / reasons |
| `source` | all | no | Producer `kind`, `batchId`, `region` |
| `provenance` | all | yes | Origin of every answer (`turns`) |
| `consent` | all | yes | `purposes` must include `llm_training`; optional `ids`, `textVersion` |
| `anonymization` | all | yes | `status` other than `none` (`redacted`, `hashed`, `not_applicable`, …) |
| `review` | all | yes | `status` enum; optional `by` (`auto`\|`reviewer`\|`user` or reviewer id), `at`, `batchId`, `sampled`, `judgeScore`, `judgeModel` |
| `locale` | all | no | BCP 47, e.g. `en-US` |
| `productArea` | all | no | Product slice |
| `createdAt` | all | no | RFC 3339 timestamp |
| `split` | all | no | `train` \| `validation` \| `test` \| `holdout_eval` \| `unseen` |
| `datasetVersion` | all | no | Immutable dataset version id after publish |

### Messages

| Field | Required | Notes |
| --- | --- | --- |
| `role` | yes | `system` \| `user` \| `assistant` |
| `content` | yes | Non-empty string |
| `generator` | assistant only | Allow-listed model / `human_edit` / `godudy-rag` |

### Provenance turn

| Field | Required | Notes |
| --- | --- | --- |
| `model` | yes | Same identity as `generator` |
| `training_allowed` | yes | JSON Schema const `true` |
| `message_index` | no | Index into `messages`, `chosen`, or `rejected` |
| `target` | no | `messages` \| `chosen` \| `rejected` \| `query` \| `positives` \| `hardNegatives` |
| `provider` | no | e.g. `local`, `cloud_ru` |
| `license` | no | e.g. `Apache-2.0` |

### Score (Langfuse)

| Field | Required | Notes |
| --- | --- | --- |
| `name` | yes | Axis name |
| `value` | yes | number, boolean, or string |
| `dataType` | yes | `NUMERIC` \| `CATEGORICAL` \| `BOOLEAN` |
| `source` | yes | `ANNOTATION` \| `API` \| `EVAL` |
| `comment` | no | |
| `stringValue` | no | |
| `traceId` | no | |
| `observationId` | no | |
| `sessionId` | no | |
| `configId` | no | |

## Mapping to Langfuse objects

| Langfuse | llm-trainer/v1 |
| --- | --- |
| DatasetItem.input | `input` (retrieval: also `query.text`) |
| DatasetItem.expectedOutput | `expectedOutput` (retrieval: first `positives[].text`) |
| DatasetItem.metadata | `metadata` |
| DatasetItem.sourceTraceId | `sourceTraceId` |
| DatasetItem.sourceObservationId | `sourceObservationId` |
| Trace / Observation (generation) input, output, model | `observation.input`, `.output`, `.model` |
| Score.name / value / dataType / source / comment | `scores[]` |
| ScoreConfig | `scoreConfigs[]` |
| sessionId | `sessionId` |
| Dataset (container) | training dataset + `datasetVersion` after publish |

Langfuse has no SFT/DPO pair, no retrieval pair, and no training gates.
Those are extensions: `messages`, `chosen`, `rejected`, `query`,
`positives`, `hardNegatives`, `provenance`, `consent`, `anonymization`,
`review`, `split`. An adapter that only copies `input`/`expectedOutput` will
fail validation until the gates and provenance are filled. For retrieval,
set `query.generator` (human or allow-listed model) — synthetic queries
count as answers.

## Validate

```sh
llm-trainer validate testdata/sample.jsonl
llm-trainer validate --json testdata/forbidden.jsonl
llm-trainer action trainer.validate --input '{"jsonl":"{...}"}'
```

REST `POST /api/v1/datasets/{ds}/actions/trainer.validate` and MCP
`trainer.validate` are the same check. They do not import.

Golden files: `testdata/conformance/v1/`.
