package trainer

import (
	"encoding/json"

	"github.com/fastygo/llm-trainer/pkg/judge"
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
	svc   *service.CoreService
	judge judge.Judge
}

// NewModule constructs the trainer module. If j is nil, the deterministic stub judge is used.
func NewModule(svc *service.CoreService, j judge.Judge) *Module {
	if j == nil {
		j = judge.Stub{}
	}
	return &Module{svc: svc, judge: j}
}

func (m *Module) Name() string { return "trainer" }

func (m *Module) Actions() map[string]ports.ActionHandler {
	return map[string]ports.ActionHandler{
		"import_jsonl":     m.handleImportJSONL,
		"runs.create":      m.handleRunCreate,
		"runs.approve":     m.handleRunApprove,
		"runs.reject":      m.handleRunReject,
		"runs.cancel":      m.handleRunCancel,
		"runs.claim":       m.handleRunClaim,
		"runs.report":      m.handleRunReport,
		"models.promote":   m.handleModelPromote,
		"exports.create":   m.handleExportCreate,
		"bundles.create":   m.handleBundleCreate,
		"eval.score":       m.handleEvalScore,
		"runs.next_queued": m.handleNextQueued,
	}
}

func (m *Module) ActionCapabilities() map[string]domain.Capability {
	return map[string]domain.Capability{
		"import_jsonl":     domain.CapRecordsWrite,
		"runs.create":      domain.CapRecordsWrite,
		"runs.approve":     domain.CapRecordsWrite,
		"runs.reject":      domain.CapRecordsWrite,
		"runs.cancel":      domain.CapRecordsWrite,
		"runs.claim":       domain.CapRecordsWrite,
		"runs.report":      domain.CapRecordsWrite,
		"models.promote":   domain.CapRecordsWrite,
		"exports.create":   domain.CapRecordsWrite,
		"bundles.create":   domain.CapRecordsWrite,
		"eval.score":       domain.CapRecordsWrite,
		"runs.next_queued": domain.CapRecordsRead,
	}
}

func (m *Module) MCPTools() []ports.MCPToolSpec {
	return []ports.MCPToolSpec{
		{Name: "trainer.import_jsonl", Description: "Import JSONL records into a training dataset with provenance validation", RequiredCap: domain.CapRecordsWrite, Action: "trainer.import_jsonl"},
		{Name: "trainer.runs.create", Description: "Create a training run in pending_approval with a cost and time estimate", RequiredCap: domain.CapRecordsWrite, Action: "trainer.runs.create"},
		{Name: "trainer.runs.approve", Description: "Approve a pending run so the worker may claim it (queued)", RequiredCap: domain.CapRecordsWrite, Action: "trainer.runs.approve"},
		{Name: "trainer.runs.reject", Description: "Reject a pending run", RequiredCap: domain.CapRecordsWrite, Action: "trainer.runs.reject"},
		{Name: "trainer.runs.cancel", Description: "Cancel a pending or queued run", RequiredCap: domain.CapRecordsWrite, Action: "trainer.runs.cancel"},
		{Name: "trainer.runs.claim", Description: "Worker: claim the next queued run", RequiredCap: domain.CapRecordsWrite, Action: "trainer.runs.claim"},
		{Name: "trainer.runs.report", Description: "Worker: report status and metrics for a running job", RequiredCap: domain.CapRecordsWrite, Action: "trainer.runs.report"},
		{Name: "trainer.runs.next_queued", Description: "List the next queued run without claiming it", RequiredCap: domain.CapRecordsRead, Action: "trainer.runs.next_queued"},
		{Name: "trainer.models.promote", Description: "Promote a trained model into the registry after eval", RequiredCap: domain.CapRecordsWrite, Action: "trainer.models.promote"},
		{Name: "trainer.exports.create", Description: "Register a GGUF Q8_0 export for a model", RequiredCap: domain.CapRecordsWrite, Action: "trainer.exports.create"},
		{Name: "trainer.bundles.create", Description: "Create a bundle of weights, datasets, eval suite, recipe and harness", RequiredCap: domain.CapRecordsWrite, Action: "trainer.bundles.create"},
		{Name: "trainer.eval.score", Description: "Score an eval case with the configured judge (stub or GigaChat)", RequiredCap: domain.CapRecordsWrite, Action: "trainer.eval.score"},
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
