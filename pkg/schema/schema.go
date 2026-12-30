// Package schema holds the Entity v3 model for the LLM Trainer domain.
package schema

import (
	"encoding/json"

	"github.com/fastygo/server/pkg/entity"
)

// DefaultDatasetID is the server dataset created by install/seed.
const DefaultDatasetID = "trainer"

// ParseAndValidate validates the trainer Entity v3 model through fastygo/server's Gate.
func ParseAndValidate(raw json.RawMessage) (entity.Model, string, error) {
	return entity.NewGate().ParseAndValidate(raw)
}

// EntityModel returns the LLM Trainer Entity v3 schema.
//
// Vocabulary follows Langfuse (datasets, dataset items, experiments, scores) plus
// training-only collections (runs, adapters, sweeps, review_batches, models, exports, bundles).
func EntityModel() json.RawMessage {
	return json.RawMessage(entityModelJSON)
}

const entityModelJSON = `{
  "$schema": "urn:smarty-cab:entity:3",
  "version": 3,
  "name": "fastygo-llm-trainer",
  "collections": [
    {
      "name": "datasets",
      "fields": [
        {"name": "name", "type": "string", "required": true},
        {"name": "version", "type": "string"},
        {"name": "description", "type": "text"},
        {"name": "locale", "type": "string"},
        {"name": "status", "type": "enum", "options": [{"value": "draft"}, {"value": "published"}, {"value": "archived"}]},
        {"name": "itemCount", "type": "integer"},
        {"name": "manifest", "type": "json"},
        {"name": "latestVersionId", "type": "string"}
      ]
    },
    {
      "name": "dataset_versions",
      "fields": [
        {"name": "datasetId", "type": "string", "required": true},
        {"name": "version", "type": "string", "required": true},
        {"name": "hash", "type": "string", "required": true},
        {"name": "manifest", "type": "json", "required": true},
        {"name": "itemCount", "type": "integer"},
        {"name": "trainCount", "type": "integer"},
        {"name": "frozenAt", "type": "datetime"}
      ]
    },
    {
      "name": "dataset_items",
      "fields": [
        {"name": "datasetId", "type": "string", "required": true},
        {"name": "type", "type": "enum", "required": true, "options": [{"value": "conversation"}, {"value": "feedback"}, {"value": "sft"}, {"value": "dpo"}, {"value": "retrieval"}]},
        {"name": "recordId", "type": "string", "required": true},
        {"name": "messages", "type": "json", "required": true},
        {"name": "chosen", "type": "json"},
        {"name": "rejected", "type": "json"},
        {"name": "query", "type": "json"},
        {"name": "positives", "type": "json"},
        {"name": "hardNegatives", "type": "json"},
        {"name": "signal", "type": "json"},
        {"name": "source", "type": "json"},
        {"name": "provenance", "type": "json", "required": true},
        {"name": "consent", "type": "json"},
        {"name": "anonymization", "type": "json"},
        {"name": "locale", "type": "string"},
        {"name": "productArea", "type": "enum", "options": [{"value": "yself"}, {"value": "yselfmade"}, {"value": "frameworks"}, {"value": "site_builder"}, {"value": "learning"}, {"value": "onboarding"}, {"value": "other"}]},
        {"name": "split", "type": "enum", "options": [{"value": "train"}, {"value": "validation"}, {"value": "test"}, {"value": "holdout_eval"}]},
        {"name": "reviewStatus", "type": "enum", "options": [{"value": "pending"}, {"value": "approved"}, {"value": "rejected"}, {"value": "needs_edit"}, {"value": "disputed"}, {"value": "needs_rework"}]},
        {"name": "batchId", "type": "string"},
        {"name": "sampled", "type": "boolean"},
        {"name": "judgeScore", "type": "number"},
        {"name": "judgeModel", "type": "string"},
        {"name": "humanVerdict", "type": "string"},
        {"name": "payload", "type": "json"}
      ]
    },
    {
      "name": "review_batches",
      "fields": [
        {"name": "name", "type": "string", "required": true},
        {"name": "datasetId", "type": "string"},
        {"name": "status", "type": "enum", "options": [{"value": "pending_review"}, {"value": "accepted"}, {"value": "needs_rework"}]},
        {"name": "itemIds", "type": "json"},
        {"name": "sampledIds", "type": "json"},
        {"name": "sampleRate", "type": "number"},
        {"name": "sampleSeed", "type": "integer"},
        {"name": "errorThreshold", "type": "number"},
        {"name": "errorRate", "type": "number"},
        {"name": "judgeModel", "type": "string"},
        {"name": "passed", "type": "integer"},
        {"name": "rejected", "type": "integer"},
        {"name": "disputed", "type": "integer"},
        {"name": "versionId", "type": "string"}
      ]
    },
    {
      "name": "eval_suites",
      "fields": [
        {"name": "name", "type": "string", "required": true},
        {"name": "version", "type": "string"},
        {"name": "description", "type": "text"},
        {"name": "status", "type": "enum", "options": [{"value": "draft"}, {"value": "active"}, {"value": "archived"}]},
        {"name": "scoreConfig", "type": "json"}
      ]
    },
    {
      "name": "eval_cases",
      "fields": [
        {"name": "suiteId", "type": "string", "required": true},
        {"name": "input", "type": "text", "required": true},
        {"name": "expected", "type": "text"},
        {"name": "context", "type": "json"},
        {"name": "axis", "type": "enum", "options": [{"value": "russian"}, {"value": "rag_faithfulness"}, {"value": "tone"}, {"value": "imagery"}, {"value": "clarity"}]},
        {"name": "split", "type": "enum", "options": [{"value": "train"}, {"value": "validation"}, {"value": "test"}, {"value": "holdout_eval"}, {"value": "unseen"}]}
      ]
    },
    {
      "name": "experiments",
      "fields": [
        {"name": "name", "type": "string", "required": true},
        {"name": "suiteId", "type": "string", "required": true},
        {"name": "modelId", "type": "string"},
        {"name": "runId", "type": "string"},
        {"name": "status", "type": "enum", "options": [{"value": "pending"}, {"value": "running"}, {"value": "succeeded"}, {"value": "failed"}]},
        {"name": "summary", "type": "json"}
      ]
    },
    {
      "name": "scores",
      "fields": [
        {"name": "experimentId", "type": "string", "required": true},
        {"name": "caseId", "type": "string", "required": true},
        {"name": "axis", "type": "enum", "required": true, "options": [{"value": "russian"}, {"value": "rag_faithfulness"}, {"value": "tone"}, {"value": "imagery"}, {"value": "clarity"}]},
        {"name": "value", "type": "number", "required": true},
        {"name": "explanation", "type": "text"},
        {"name": "judge", "type": "string"}
      ]
    },
    {
      "name": "runs",
      "fields": [
        {"name": "name", "type": "string"},
        {"name": "type", "type": "enum", "required": true, "options": [{"value": "sft"}, {"value": "dpo"}, {"value": "embedding"}, {"value": "merge"}]},
        {"name": "baseModel", "type": "string", "required": true},
        {"name": "datasetId", "type": "string", "required": true},
        {"name": "datasetVersionId", "type": "string"},
        {"name": "datasetVersionHash", "type": "string"},
        {"name": "trainRecordIds", "type": "json"},
        {"name": "evalSuiteId", "type": "string"},
        {"name": "recipe", "type": "json", "required": true},
        {"name": "status", "type": "enum", "required": true, "options": [{"value": "pending_approval"}, {"value": "queued"}, {"value": "running"}, {"value": "succeeded"}, {"value": "failed"}, {"value": "rejected"}, {"value": "cancelled"}]},
        {"name": "approvalState", "type": "enum", "required": true, "options": [{"value": "pending"}, {"value": "approved"}, {"value": "rejected"}]},
        {"name": "estimateCostUsd", "type": "number"},
        {"name": "estimateSeconds", "type": "integer"},
        {"name": "actualCostUsd", "type": "number"},
        {"name": "actualSeconds", "type": "integer"},
        {"name": "approvedBy", "type": "string"},
        {"name": "approvedAt", "type": "datetime"},
        {"name": "metrics", "type": "json"},
        {"name": "outputModelId", "type": "string"},
        {"name": "error", "type": "text"},
        {"name": "workerId", "type": "string"},
        {"name": "leaseToken", "type": "string"},
        {"name": "leaseUntil", "type": "datetime"},
        {"name": "adapterPath", "type": "string"},
        {"name": "fromAdapterId", "type": "string"},
        {"name": "outputAdapterId", "type": "string"},
        {"name": "sweepId", "type": "string"},
        {"name": "gpu", "type": "json"}
      ]
    },
    {
      "name": "sweeps",
      "fields": [
        {"name": "name", "type": "string", "required": true},
        {"name": "datasetId", "type": "string"},
        {"name": "type", "type": "string"},
        {"name": "status", "type": "enum", "options": [{"value": "pending_approval"}, {"value": "approved"}, {"value": "completed"}, {"value": "cancelled"}]},
        {"name": "recipe", "type": "json"},
        {"name": "ranks", "type": "json"},
        {"name": "learningRates", "type": "json"},
        {"name": "runIds", "type": "json"},
        {"name": "maxTrials", "type": "integer"},
        {"name": "winnerRunId", "type": "string"},
        {"name": "summary", "type": "json"},
        {"name": "estimateCostUsd", "type": "number"},
        {"name": "estimateSeconds", "type": "integer"},
        {"name": "requiresGpu", "type": "boolean"}
      ]
    },
    {
      "name": "adapters",
      "fields": [
        {"name": "name", "type": "string", "required": true},
        {"name": "version", "type": "integer", "required": true},
        {"name": "baseModel", "type": "string"},
        {"name": "fromRunId", "type": "string"},
        {"name": "parentAdapterId", "type": "string"},
        {"name": "modelId", "type": "string"},
        {"name": "adapterPath", "type": "string"},
        {"name": "evalSummary", "type": "json"},
        {"name": "evalMode", "type": "string"},
        {"name": "evalSuiteId", "type": "string"},
        {"name": "status", "type": "enum", "options": [{"value": "ready"}, {"value": "eval_passed"}, {"value": "eval_failed"}, {"value": "merged"}]},
        {"name": "merged", "type": "boolean"},
        {"name": "mergedRunId", "type": "string"},
        {"name": "datasetId", "type": "string"},
        {"name": "recipe", "type": "json"}
      ]
    },
    {
      "name": "models",
      "fields": [
        {"name": "name", "type": "string", "required": true},
        {"name": "baseModel", "type": "string", "required": true},
        {"name": "runId", "type": "string"},
        {"name": "datasetVersion", "type": "string"},
        {"name": "promoted", "type": "boolean"},
        {"name": "merged", "type": "boolean"},
        {"name": "adapterId", "type": "string"},
        {"name": "channel", "type": "string"},
        {"name": "promotedAt", "type": "datetime"},
        {"name": "adapterPath", "type": "string"},
        {"name": "artifactPath", "type": "string"},
        {"name": "quant", "type": "enum", "options": [{"value": "bf16"}, {"value": "gguf_q8_0"}, {"value": "onnx"}]},
        {"name": "artifactSha256", "type": "string"},
        {"name": "evalSummary", "type": "json"},
        {"name": "lastReindex", "type": "json"}
      ]
    },
    {
      "name": "exports",
      "fields": [
        {"name": "modelId", "type": "string", "required": true},
        {"name": "format", "type": "enum", "required": true, "options": [{"value": "gguf_q8_0"}, {"value": "onnx"}]},
        {"name": "path", "type": "string"},
        {"name": "status", "type": "enum", "required": true, "options": [{"value": "pending"}, {"value": "running"}, {"value": "succeeded"}, {"value": "failed"}]},
        {"name": "sha256", "type": "string"}
      ]
    },
    {
      "name": "bundles",
      "fields": [
        {"name": "name", "type": "string", "required": true},
        {"name": "modelId", "type": "string", "required": true},
        {"name": "exportId", "type": "string"},
        {"name": "datasetIds", "type": "json"},
        {"name": "evalSuiteId", "type": "string"},
        {"name": "recipe", "type": "json"},
        {"name": "harness", "type": "json"},
        {"name": "path", "type": "string"},
        {"name": "status", "type": "enum", "required": true, "options": [{"value": "pending"}, {"value": "succeeded"}, {"value": "failed"}]}
      ]
    }
  ]
}`
