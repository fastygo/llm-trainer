package trainer

import (
	"encoding/json"
	"time"

	"github.com/fastygo/llm-trainer/pkg/embedder"
	"github.com/fastygo/llm-trainer/pkg/gpu"
	"github.com/fastygo/llm-trainer/pkg/judge"
	"github.com/fastygo/llm-trainer/pkg/langfuse"
	"github.com/fastygo/llm-trainer/pkg/reindex"
	"github.com/fastygo/server/pkg/ports"
	"github.com/fastygo/server/pkg/service"
)

var (
	_ ports.Module        = (*Module)(nil)
	_ ports.DatasetModule = (*Module)(nil)
)

// Module is the LLM Trainer domain pack for fastygo/server.
type Module struct {
	svc            *service.CoreService
	judge          judge.Judge
	generator      Generator
	now            func() time.Time
	leaseTTL       time.Duration
	bundleRoot     string
	langfuse       *langfuse.Client
	gpu            gpu.Provider
	gpuFake        *gpu.Fake
	reindexAdapter reindex.Adapter
	encoder        embedder.Encoder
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

// SetEncoder sets the retrieval encoder the trainer uses for promotable eval.
func (m *Module) SetEncoder(e embedder.Encoder) { m.encoder = e }

func (m *Module) clock() time.Time {
	if m.now != nil {
		return m.now().UTC()
	}
	return time.Now().UTC()
}

func (m *Module) Name() string { return "trainer" }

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
