package gpu_test

import (
	"context"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/gpu"
)

func TestFakeProviderQuoteAndStart(t *testing.T) {
	p := &gpu.Fake{}
	q, err := p.Quote(context.Background(), gpu.Spec{GPUType: "a100", Count: 1, RunID: "r1"})
	if err != nil || !q.RequiresGPU || q.CostUSD <= 0 {
		t.Fatalf("quote: %+v %v", q, err)
	}
	if _, err := p.Start(context.Background(), gpu.Spec{RunID: "r1"}); err == nil {
		t.Fatal("start without worker token must fail")
	}
	inst, err := p.Start(context.Background(), gpu.Spec{RunID: "r1", WorkerToken: "wt"})
	if err != nil || inst.ID == "" {
		t.Fatalf("start: %+v %v", inst, err)
	}
	if err := p.Stop(context.Background(), inst.ID); err != nil {
		t.Fatal(err)
	}
}
