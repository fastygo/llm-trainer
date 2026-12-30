# llm-trainer/v1

JSON Schema Draft 2020-12 for one JSONL training record. This directory is the
published contract: Go import validation loads these files, it does not keep a
parallel hand-written copy of the field rules.

| File | Role |
| --- | --- |
| `record.schema.json` | Single source of truth (`oneOf` conversation, feedback, sft, dpo, retrieval) |
| `conversation.schema.json` | Type entry that `$ref`s `#/$defs/conversationRecord` |
| `feedback.schema.json` | Type entry that `$ref`s `#/$defs/feedbackRecord` |
| `sft.schema.json` | Type entry that `$ref`s `#/$defs/sftRecord` |
| `dpo.schema.json` | Type entry that `$ref`s `#/$defs/dpoRecord` |
| `retrieval.schema.json` | Type entry that `$ref`s `#/$defs/retrievalRecord` |
| `recipe.schema.json` | LoRA/MNRL training recipe (`exportQuant` is `gguf_q8_0` only) |
| `SHA256SUMS` | SHA-256 pin of the schema files (`scripts/hash-contracts.sh`) |

Every record must set `"contract": "llm-trainer/v1"`. Unknown or missing values
are rejected. Mandatory consent (`llm_training`), anonymization (not `none`),
and review (required object; train-ready status is `approved`) live in this schema. Provenance allow-list and the
frontier ban are applied in Go after schema success (substring matching is not
expressed in the schema).
