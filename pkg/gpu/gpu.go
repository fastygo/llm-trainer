package gpu

import (
	"context"
	"fmt"
	"sync"
)

// Spec is a rental request. Cost is a planning figure until the owner approves start.
type Spec struct {
	Provider    string `json:"provider"`
	GPUType     string `json:"gpuType"`
	Count       int    `json:"count"`
	Image       string `json:"image"`
	RunID       string `json:"runId"`
	WorkerToken string `json:"workerToken,omitempty"`
}

// Quote is a planning estimate, not a bill.
type Quote struct {
	Provider    string  `json:"provider"`
	CostUSD     float64 `json:"costUsd"`
	Seconds     int     `json:"seconds"`
	RequiresGPU bool    `json:"requiresGpu"`
	Note        string  `json:"note"`
}

// Instance is a remote worker the fake or real provider started.
type Instance struct {
	ID     string `json:"id"`
	Host   string `json:"host"`
	RunID  string `json:"runId"`
	Status string `json:"status"`
}

// Provider rents GPUs. Real Cloud.ru / RunPod adapters implement this; tests use Fake.
type Provider interface {
	Name() string
	Quote(ctx context.Context, spec Spec) (Quote, error)
	Start(ctx context.Context, spec Spec) (Instance, error)
	Stop(ctx context.Context, id string) error
}

// Fake records calls and never talks to a cloud.
type Fake struct {
	mu        sync.Mutex
	Quotes    []Spec
	Starts    []Spec
	Stops     []string
	Instances map[string]Instance
}

func (f *Fake) Name() string { return "fake" }

func (f *Fake) Quote(_ context.Context, spec Spec) (Quote, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.Quotes = append(f.Quotes, spec)
	n := spec.Count
	if n < 1 {
		n = 1
	}
	return Quote{
		Provider:    f.Name(),
		CostUSD:     1.80 * float64(n),
		Seconds:     3600,
		RequiresGPU: true,
		Note:        "Planning estimate, not a quote. Approve before start.",
	}, nil
}

func (f *Fake) Start(_ context.Context, spec Spec) (Instance, error) {
	if spec.WorkerToken == "" {
		return Instance{}, fmt.Errorf("worker token is required to start a remote worker")
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.Instances == nil {
		f.Instances = map[string]Instance{}
	}
	f.Starts = append(f.Starts, spec)
	id := fmt.Sprintf("fake-%d", len(f.Starts))
	inst := Instance{ID: id, Host: "127.0.0.1:9", RunID: spec.RunID, Status: "running"}
	f.Instances[id] = inst
	return inst, nil
}

func (f *Fake) Stop(_ context.Context, id string) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.Stops = append(f.Stops, id)
	delete(f.Instances, id)
	return nil
}
