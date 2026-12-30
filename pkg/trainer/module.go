package trainer

import (
	"encoding/json"
	"time"

	"github.com/fastygo/llm-trainer/pkg/gpu"
	"github.com/fastygo/llm-trainer/pkg/judge"
	"github.com/fastygo/llm-trainer/pkg/langfuse"
	"github.com/fastygo/server/pkg/domain"
	"github.com/fastygo/server/pkg/ports"
	"github.com/fastygo/server/pkg/service"
)

var (
	_ ports.Module        = (*Module)(nil)
	_ ports.DatasetModule = (*Module)(nil)
)

// Module is the LLM Trainer domain pack for fastygo/server.
type Module struct {
	svc        *service.CoreService
	judge      judge.Judge
	generator  Generator
	now        func() time.Time
	leaseTTL   time.Duration
	bundleRoot string
	langfuse   *langfuse.Client
	gpu        gpu.Provider
	gpuFake    *gpu.Fake
}

// NewModule constructs the trainer module. If j is nil, the deterministic stub judge is used.
func NewModule(svc *service.CoreService, j judge.Judge) *Module {
	if j == nil {
		j = judge.Stub{}
	}
	return &Module{svc: svc, judge: j, generator: UniqueStubGenerator{}, leaseTTL: DefaultLeaseTTL}
}

// SetGenerator overrides how the arena produces model answers (tests).
func (m *Module) SetGenerator(g Generator) {
	if g != nil {
		m.generator = g
	}
}

// SetJudge overrides the eval judge (tests).
func (m *Module) SetJudge(j judge.Judge) {
	if j != nil {
		m.judge = j
	}
}

// SetClock overrides time.Now (tests).
func (m *Module) SetClock(now func() time.Time) { m.now = now }

// SetLeaseTTL overrides the worker lease lifetime (tests).
func (m *Module) SetLeaseTTL(d time.Duration) {
	if d > 0 {
		m.leaseTTL = d
	}
}

// SetBundleRoot is the directory where bundle zip files are written.
func (m *Module) SetBundleRoot(dir string) { m.bundleRoot = dir }

func (m *Module) clock() time.Time {
	if m.now != nil {
		return m.now().UTC()
	}
	return time.Now().UTC()
}

func (m *Module) Name() string { return "trainer" }

// CLIActionNames is the MCP tool list the CLI wraps one-for-one.
func CLIActionNames() []string {
	tools := (*Module)(nil).MCPTools()
	out := make([]string, 0, len(tools))
	for _, t := range tools {
		out = append(out, t.Name)
	}
	return out
}

func (m *Module) Actions() map[string]ports.ActionHandler {
	return map[string]ports.ActionHandler{
		"validate":            m.handleValidate,
		"import_jsonl":        m.handleImportJSONL,
		"datasets.publish":    m.handleDatasetsPublish,
		"runs.create":         m.handleRunCreate,
		"runs.approve":        m.handleRunApprove,
		"runs.reject":         m.handleRunReject,
		"runs.cancel":         m.handleRunCancel,
		"runs.claim":          m.handleRunClaim,
		"runs.report":         m.handleRunReport,
		"models.promote":      m.handleModelPromote,
		"exports.create":      m.handleExportCreate,
		"bundles.create":      m.handleBundleCreate,
		"eval.score":          m.handleEvalScore,
		"eval.human_score":    m.handleEvalHumanScore,
		"eval.arena":          m.handleEvalArena,
		"eval.reviewer_queue": m.handleEvalReviewerQueue,
		"eval.pairwise":       m.handleEvalPairwise,
		"eval.rag_compare":    m.handleEvalRAGCompare,
		"models.rollback":     m.handleModelRollback,
		"eval.score_config":   m.handleEvalScoreConfig,
		"eval.compare":        m.handleEvalCompare,
		"langfuse.import":     m.handleLangfuseImport,
		"gpu.quote":           m.handleGPUQuote,
		"gpu.start":           m.handleGPUStart,
		"gpu.stop":            m.handleGPUStop,
		"preview":             m.handlePreview,
		"runs.next_queued":    m.handleNextQueued,
	}
}

func (m *Module) ActionCapabilities() map[string]domain.Capability {
	return map[string]domain.Capability{
		"validate":            domain.CapRecordsRead,
		"import_jsonl":        domain.CapRecordsWrite,
		"datasets.publish":    domain.CapRecordsWrite,
		"runs.create":         domain.CapRecordsWrite,
		"runs.approve":        CapApprove,
		"runs.reject":         CapApprove,
		"runs.cancel":         domain.CapRecordsWrite,
		"runs.claim":          domain.CapRecordsWrite,
		"runs.report":         domain.CapRecordsWrite,
		"models.promote":      CapApprove,
		"exports.create":      domain.CapRecordsWrite,
		"bundles.create":      domain.CapRecordsWrite,
		"eval.score":          domain.CapRecordsWrite,
		"eval.human_score":    CapApprove,
		"eval.arena":          domain.CapRecordsWrite,
		"eval.reviewer_queue": domain.CapRecordsRead,
		"eval.pairwise":       CapApprove,
		"eval.rag_compare":    domain.CapRecordsWrite,
		"models.rollback":     CapApprove,
		"eval.score_config":   CapApprove,
		"eval.compare":        domain.CapRecordsRead,
		"langfuse.import":     domain.CapRecordsWrite,
		"gpu.quote":           domain.CapRecordsRead,
		"gpu.start":           CapApprove,
		"gpu.stop":            CapApprove,
		"preview":             domain.CapRecordsRead,
		"runs.next_queued":    domain.CapRecordsRead,
	}
}

func (m *Module) MCPTools() []ports.MCPToolSpec {
	return []ports.MCPToolSpec{
		{Name: "trainer.validate", Description: "Validate llm-trainer/v1 JSONL without importing (contract, schema, provenance)", RequiredCap: domain.CapRecordsRead, Action: "trainer.validate"},
		{Name: "trainer.import_jsonl", Description: "Import JSONL records into a training dataset with provenance validation", RequiredCap: domain.CapRecordsWrite, Action: "trainer.import_jsonl"},
		{Name: "trainer.datasets.publish", Description: "Freeze an immutable dataset version with a SHA-256 manifest", RequiredCap: domain.CapRecordsWrite, Action: "trainer.datasets.publish"},
		{Name: "trainer.runs.create", Description: "Create a training run in pending_approval with a cost and time estimate", RequiredCap: domain.CapRecordsWrite, Action: "trainer.runs.create"},
		{Name: "trainer.runs.approve", Description: "Owner-only: approve a pending run so the worker may claim it (queued)", RequiredCap: CapApprove, Action: "trainer.runs.approve"},
		{Name: "trainer.runs.reject", Description: "Owner-only: reject a pending run", RequiredCap: CapApprove, Action: "trainer.runs.reject"},
		{Name: "trainer.runs.cancel", Description: "Cancel a pending or queued run", RequiredCap: domain.CapRecordsWrite, Action: "trainer.runs.cancel"},
		{Name: "trainer.runs.claim", Description: "Worker: claim the next queued run", RequiredCap: domain.CapRecordsWrite, Action: "trainer.runs.claim"},
		{Name: "trainer.runs.report", Description: "Worker: report status and metrics for a running job", RequiredCap: domain.CapRecordsWrite, Action: "trainer.runs.report"},
		{Name: "trainer.runs.next_queued", Description: "List the next queued run without claiming it", RequiredCap: domain.CapRecordsRead, Action: "trainer.runs.next_queued"},
		{Name: "trainer.models.promote", Description: "Owner-only: promote a trained model into the registry after eval", RequiredCap: CapApprove, Action: "trainer.models.promote"},
		{Name: "trainer.exports.create", Description: "Register a GGUF Q8_0 export for a model", RequiredCap: domain.CapRecordsWrite, Action: "trainer.exports.create"},
		{Name: "trainer.bundles.create", Description: "Create a bundle of weights, datasets, eval suite, recipe and harness", RequiredCap: domain.CapRecordsWrite, Action: "trainer.bundles.create"},
		{Name: "trainer.eval.score", Description: "Score an eval case with the configured judge (stub or GigaChat)", RequiredCap: domain.CapRecordsWrite, Action: "trainer.eval.score"},
		{Name: "trainer.eval.human_score", Description: "Owner-only: record a human label on a holdout case", RequiredCap: CapApprove, Action: "trainer.eval.human_score"},
		{Name: "trainer.eval.arena", Description: "Generate answers per model version and score a case x version matrix", RequiredCap: domain.CapRecordsWrite, Action: "trainer.eval.arena"},
		{Name: "trainer.eval.reviewer_queue", Description: "List holdout cases that still need a human label", RequiredCap: domain.CapRecordsRead, Action: "trainer.eval.reviewer_queue"},
		{Name: "trainer.eval.pairwise", Description: "Owner-only: blind A/B preference between two model versions", RequiredCap: CapApprove, Action: "trainer.eval.pairwise"},
		{Name: "trainer.eval.rag_compare", Description: "Generate and score the same case with and without RAG context", RequiredCap: domain.CapRecordsWrite, Action: "trainer.eval.rag_compare"},
		{Name: "trainer.models.rollback", Description: "Owner-only: restore a previously passing model as the promoted channel head", RequiredCap: CapApprove, Action: "trainer.models.rollback"},
		{Name: "trainer.eval.score_config", Description: "Owner-only: get or save the scoring axes and threshold for an eval suite", RequiredCap: CapApprove, Action: "trainer.eval.score_config"},
		{Name: "trainer.eval.compare", Description: "Compare two experiment summaries side by side", RequiredCap: domain.CapRecordsRead, Action: "trainer.eval.compare"},
		{Name: "trainer.langfuse.import", Description: "Import Langfuse datasets and scores through the public API adapter", RequiredCap: domain.CapRecordsWrite, Action: "trainer.langfuse.import"},
		{Name: "trainer.gpu.quote", Description: "Planning estimate for a rented GPU worker (not a quote)", RequiredCap: domain.CapRecordsRead, Action: "trainer.gpu.quote"},
		{Name: "trainer.gpu.start", Description: "Owner-only: start a remote GPU worker for an approved run", RequiredCap: CapApprove, Action: "trainer.gpu.start"},
		{Name: "trainer.gpu.stop", Description: "Owner-only: stop a remote GPU worker", RequiredCap: CapApprove, Action: "trainer.gpu.stop"},
		{Name: "trainer.preview", Description: "List pending_approval runs with cost and time estimates for the approve-spend dialog", RequiredCap: domain.CapRecordsRead, Action: "trainer.preview"},
	}
}

func asString(v any) string {
	if v == nil {
		return ""
	}
	if s, ok := v.(string); ok {
		return s
	}
	b, _ := json.Marshal(v)
	return string(b)
}

func asInt64(v any) int64 {
	switch n := v.(type) {
	case int:
		return int64(n)
	case int64:
		return n
	case float64:
		return int64(n)
	default:
		return 0
	}
}

func asFloat64(v any) float64 {
	switch n := v.(type) {
	case float64:
		return n
	case float32:
		return float64(n)
	case int:
		return float64(n)
	case int64:
		return float64(n)
	case json.Number:
		f, _ := n.Float64()
		return f
	default:
		return 0
	}
}
