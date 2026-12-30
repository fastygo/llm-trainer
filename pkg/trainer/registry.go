package trainer

import (
	"strings"

	"github.com/fastygo/server/pkg/domain"
	"github.com/fastygo/server/pkg/ports"
)

// ActionDef is one trainer operation. REST, MCP, CLI, and the operator UI
// are generated from this catalog so a missing surface fails TestActionParity.
type ActionDef struct {
	Key         string
	Description string
	Cap         domain.Capability
	OwnerOnly   bool
	WorkerOnly  bool
}

// Name is the MCP / REST / CLI tool name (trainer.<key>).
func (d ActionDef) Name() string { return "trainer." + d.Key }

// PanelAlias is the adminity panel route suffix (dots and underscores to hyphens).
func (d ActionDef) PanelAlias() string {
	s := strings.ReplaceAll(d.Key, ".", "-")
	return strings.ReplaceAll(s, "_", "-")
}

// UI is true when the operator console and panel must expose the action.
func (d ActionDef) UI() bool { return !d.WorkerOnly }

// ActionCatalog is the single source of truth for trainer operations.
func ActionCatalog() []ActionDef {
	return []ActionDef{
		{Key: "validate", Description: "Validate llm-trainer/v1 JSONL without importing (contract, schema, provenance)", Cap: domain.CapRecordsRead},
		{Key: "import_jsonl", Description: "Import JSONL records into a training dataset with provenance validation", Cap: domain.CapRecordsWrite},
		{Key: "datasets.publish", Description: "Freeze an immutable dataset version with a SHA-256 manifest", Cap: domain.CapRecordsWrite},
		{Key: "batches.create", Description: "Ingest a review batch, judge-score items, and sample for owner review", Cap: domain.CapRecordsWrite},
		{Key: "batches.queue", Description: "List sampled batch items that still need an owner verdict", Cap: domain.CapRecordsRead},
		{Key: "batches.review", Description: "Record an owner accept/reject verdict on a sampled batch item", Cap: domain.CapRecordsWrite},
		{Key: "batches.accept", Description: "Owner-only: accept a batch when sampled error rate is within threshold", Cap: CapApprove, OwnerOnly: true},
		{Key: "batches.return", Description: "Owner-only: return a batch as needs_rework", Cap: CapApprove, OwnerOnly: true},
		{Key: "batches.calibration", Description: "Judge vs owner agreement on sampled batch items", Cap: domain.CapRecordsRead},
		{Key: "datasets.mine_hard_negatives", Description: "Mine BM25 or current-model hard negatives and publish a new immutable dataset version", Cap: domain.CapRecordsWrite},
		{Key: "runs.create", Description: "Create a training run in pending_approval with a cost and time estimate", Cap: domain.CapRecordsWrite},
		{Key: "runs.approve", Description: "Owner-only: approve a pending run so the worker may claim it (queued)", Cap: CapApprove, OwnerOnly: true},
		{Key: "runs.reject", Description: "Owner-only: reject a pending run", Cap: CapApprove, OwnerOnly: true},
		{Key: "runs.cancel", Description: "Cancel a pending or queued run", Cap: domain.CapRecordsWrite},
		{Key: "runs.claim", Description: "Worker: claim the next queued run", Cap: domain.CapRecordsWrite, WorkerOnly: true},
		{Key: "runs.report", Description: "Worker: report status and metrics for a running job", Cap: domain.CapRecordsWrite, WorkerOnly: true},
		{Key: "runs.next_queued", Description: "Worker: list the next queued run without claiming it", Cap: domain.CapRecordsRead, WorkerOnly: true},
		{Key: "models.bases", Description: "Read the base-model catalog (roles, licenses, 8B train_base cap, denylist, ggufConvert)", Cap: domain.CapRecordsRead},
		{Key: "recipes.validate", Description: "Validate a LoRA/MNRL recipe (JSON Schema, 8B cap, Q8_0-only, llama.cpp GGUF convert support)", Cap: domain.CapRecordsRead},
		{Key: "recipes.presets", Description: "List per-base LoRA presets (Q8_0 serving, to-verify untested GPU recipes)", Cap: domain.CapRecordsRead},
		{Key: "models.promote", Description: "Owner-only: promote a trained model into the registry after eval", Cap: CapApprove, OwnerOnly: true},
		{Key: "adapters.eval", Description: "Eval an adapter as base Q8_0 GGUF plus LoRA (evalMode=base_q8_lora)", Cap: domain.CapRecordsWrite},
		{Key: "adapters.compare", Description: "Compare two adapter versions side by side (eval summaries)", Cap: domain.CapRecordsRead},
		{Key: "adapters.merge", Description: "Owner-only: merge a passing adapter into a serving Q8_0 GGUF (gated on eval)", Cap: CapApprove, OwnerOnly: true},
		{Key: "adapters.continue", Description: "Create a pending SFT/DPO run that continues from an adapter version", Cap: domain.CapRecordsWrite},
		{Key: "sweeps.create", Description: "Create a bounded r×LR sweep as pending_approval trials (no GPU until owner approve)", Cap: domain.CapRecordsWrite},
		{Key: "sweeps.approve", Description: "Owner-only: approve every pending trial in a sweep so workers may claim them", Cap: CapApprove, OwnerOnly: true},
		{Key: "sweeps.compare", Description: "Langfuse-style comparison of sweep trials (val loss, overfit, winner)", Cap: domain.CapRecordsRead},
		{Key: "models.reindex", Description: "Owner-only: reindex the serving vector store (pgvector or Qdrant) from the same Q8_0 GGUF artifact used for query serving", Cap: CapApprove, OwnerOnly: true},
		{Key: "exports.create", Description: "Register a GGUF Q8_0 export (primary) or optional ONNX (embeddings, secondary)", Cap: domain.CapRecordsWrite},
		{Key: "bundles.create", Description: "Create a bundle of weights, datasets, eval suite, recipe and harness", Cap: domain.CapRecordsWrite},
		{Key: "eval.score", Description: "Score an eval case with the configured judge (stub or GigaChat)", Cap: domain.CapRecordsWrite},
		{Key: "eval.human_score", Description: "Owner-only: record a human label on a holdout case", Cap: CapApprove, OwnerOnly: true},
		{Key: "eval.arena", Description: "Generate answers per model version and score a case x version matrix", Cap: domain.CapRecordsWrite},
		{Key: "eval.retrieval", Description: "Trainer-encoded retrieval eval on the Q8_0 GGUF artifact (recall/MRR/nDCG vs base; FP32 vs Q8_0 delta); caller vectors are diagnostic-only", Cap: domain.CapRecordsWrite},
		{Key: "eval.reviewer_queue", Description: "List holdout cases that still need a human label", Cap: domain.CapRecordsRead},
		{Key: "eval.pairwise", Description: "Owner-only: blind A/B preference between two model versions", Cap: CapApprove, OwnerOnly: true},
		{Key: "eval.rag_compare", Description: "Generate and score the same case with and without RAG context", Cap: domain.CapRecordsWrite},
		{Key: "models.rollback", Description: "Owner-only: restore a previously passing model as the promoted channel head", Cap: CapApprove, OwnerOnly: true},
		{Key: "eval.score_config", Description: "Owner-only: get or save the scoring axes and threshold for an eval suite", Cap: CapApprove, OwnerOnly: true},
		{Key: "eval.compare", Description: "Compare two experiment summaries side by side", Cap: domain.CapRecordsRead},
		{Key: "langfuse.import", Description: "Import Langfuse datasets and scores through the public API adapter", Cap: domain.CapRecordsWrite},
		{Key: "gpu.quote", Description: "Planning estimate for a rented GPU worker (not a quote)", Cap: domain.CapRecordsRead},
		{Key: "gpu.start", Description: "Owner-only: start a remote GPU worker for an approved run", Cap: CapApprove, OwnerOnly: true},
		{Key: "gpu.stop", Description: "Owner-only: stop a remote GPU worker", Cap: CapApprove, OwnerOnly: true},
		{Key: "preview", Description: "List pending_approval runs with cost and time estimates for the approve-spend dialog", Cap: domain.CapRecordsRead},
	}
}

// CLIActionNames is the MCP tool list the CLI wraps one-for-one.
func CLIActionNames() []string {
	cat := ActionCatalog()
	out := make([]string, 0, len(cat))
	for _, d := range cat {
		out = append(out, d.Name())
	}
	return out
}

// PanelAliases maps panel route suffixes to trainer.* action names (operator UI only).
func PanelAliases() map[string]string {
	out := map[string]string{}
	for _, d := range ActionCatalog() {
		if !d.UI() {
			continue
		}
		out[d.PanelAlias()] = d.Name()
	}
	return out
}

func (m *Module) Actions() map[string]ports.ActionHandler {
	h := m.actionHandlers()
	out := make(map[string]ports.ActionHandler, len(h))
	for _, d := range ActionCatalog() {
		out[d.Key] = h[d.Key]
	}
	return out
}

func (m *Module) ActionCapabilities() map[string]domain.Capability {
	out := map[string]domain.Capability{}
	for _, d := range ActionCatalog() {
		out[d.Key] = d.Cap
	}
	return out
}

func (m *Module) MCPTools() []ports.MCPToolSpec {
	cat := ActionCatalog()
	out := make([]ports.MCPToolSpec, 0, len(cat))
	for _, d := range cat {
		out = append(out, ports.MCPToolSpec{
			Name:        d.Name(),
			Description: d.Description,
			RequiredCap: d.Cap,
			Action:      d.Name(),
		})
	}
	return out
}

func (m *Module) actionHandlers() map[string]ports.ActionHandler {
	return map[string]ports.ActionHandler{
		"validate":                     m.handleValidate,
		"import_jsonl":                 m.handleImportJSONL,
		"datasets.publish":             m.handleDatasetsPublish,
		"batches.create":               m.handleBatchesCreate,
		"batches.queue":                m.handleBatchesQueue,
		"batches.review":               m.handleBatchesReview,
		"batches.accept":               m.handleBatchesAccept,
		"batches.return":               m.handleBatchesReturn,
		"batches.calibration":          m.handleBatchesCalibration,
		"datasets.mine_hard_negatives": m.handleMineHardNegatives,
		"runs.create":                  m.handleRunCreate,
		"runs.approve":                 m.handleRunApprove,
		"runs.reject":                  m.handleRunReject,
		"runs.cancel":                  m.handleRunCancel,
		"runs.claim":                   m.handleRunClaim,
		"runs.report":                  m.handleRunReport,
		"models.bases":                 m.handleModelsBases,
		"recipes.validate":             m.handleRecipesValidate,
		"recipes.presets":              m.handleRecipesPresets,
		"models.promote":               m.handleModelPromote,
		"adapters.eval":                m.handleAdaptersEval,
		"adapters.compare":             m.handleAdaptersCompare,
		"adapters.merge":               m.handleAdaptersMerge,
		"adapters.continue":            m.handleAdaptersContinue,
		"sweeps.create":                m.handleSweepsCreate,
		"sweeps.approve":               m.handleSweepsApprove,
		"sweeps.compare":               m.handleSweepsCompare,
		"models.reindex":               m.handleModelReindex,
		"exports.create":               m.handleExportCreate,
		"bundles.create":               m.handleBundleCreate,
		"eval.score":                   m.handleEvalScore,
		"eval.human_score":             m.handleEvalHumanScore,
		"eval.arena":                   m.handleEvalArena,
		"eval.retrieval":               m.handleEvalRetrieval,
		"eval.reviewer_queue":          m.handleEvalReviewerQueue,
		"eval.pairwise":                m.handleEvalPairwise,
		"eval.rag_compare":             m.handleEvalRAGCompare,
		"models.rollback":              m.handleModelRollback,
		"eval.score_config":            m.handleEvalScoreConfig,
		"eval.compare":                 m.handleEvalCompare,
		"langfuse.import":              m.handleLangfuseImport,
		"gpu.quote":                    m.handleGPUQuote,
		"gpu.start":                    m.handleGPUStart,
		"gpu.stop":                     m.handleGPUStop,
		"preview":                      m.handlePreview,
		"runs.next_queued":             m.handleNextQueued,
	}
}
