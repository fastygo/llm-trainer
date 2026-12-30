package trainer

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/fastygo/llm-trainer/pkg/gpu"
	"github.com/fastygo/server/pkg/domain"
	"github.com/fastygo/server/pkg/ports"
)

func (m *Module) handleGPUQuote(ctx context.Context, req ports.ActionRequest) (any, error) {
	p := m.gpuProvider()
	var spec gpu.Spec
	if err := json.Unmarshal(req.Input, &spec); err != nil {
		return nil, fmt.Errorf("%w: invalid gpu.quote payload", domain.ErrValidation)
	}
	q, err := p.Quote(ctx, spec)
	if err != nil {
		return nil, err
	}
	return map[string]any{"quote": q, "message": "Planning estimate, not a quote. Call trainer.gpu.start after owner approval."}, nil
}

func (m *Module) handleGPUStart(ctx context.Context, req ports.ActionRequest) (any, error) {
	p := m.gpuProvider()
	var spec gpu.Spec
	if err := json.Unmarshal(req.Input, &spec); err != nil || strings.TrimSpace(spec.RunID) == "" {
		return nil, fmt.Errorf("%w: runId is required", domain.ErrValidation)
	}
	run, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColRuns, spec.RunID)
	if err != nil {
		return nil, err
	}
	st := asString(run.Data["status"])
	if st != StatusQueued && st != StatusRunning {
		return nil, fmt.Errorf("%w: gpu start requires an approved (queued or running) run; approve spend first", domain.ErrValidation)
	}
	if spec.WorkerToken == "" {
		return nil, fmt.Errorf("%w: workerToken is required to start a remote worker", domain.ErrValidation)
	}
	inst, err := p.Start(ctx, spec)
	if err != nil {
		return nil, err
	}
	out, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColRuns, run.ID, map[string]any{
		"gpu": inst,
	}, run.Version)
	if err != nil {
		return nil, err
	}
	return map[string]any{"record": out, "instance": inst}, nil
}

func (m *Module) handleGPUStop(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		InstanceID string `json:"instanceId"`
		RunID      string `json:"runId"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil || strings.TrimSpace(in.InstanceID) == "" {
		return nil, fmt.Errorf("%w: instanceId is required", domain.ErrValidation)
	}
	if err := m.gpuProvider().Stop(ctx, in.InstanceID); err != nil {
		return nil, err
	}
	if in.RunID != "" {
		if run, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColRuns, in.RunID); err == nil {
			_, _ = m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColRuns, run.ID, map[string]any{
				"gpu": map[string]any{"id": in.InstanceID, "status": "stopped"},
			}, run.Version)
		}
	}
	return map[string]any{"stopped": in.InstanceID}, nil
}

func (m *Module) gpuProvider() gpu.Provider {
	if m.gpu != nil {
		return m.gpu
	}
	if m.gpuFake == nil {
		m.gpuFake = &gpu.Fake{}
	}
	return m.gpuFake
}

func (m *Module) SetGPU(p gpu.Provider) { m.gpu = p }
