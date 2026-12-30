package trainer

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/fastygo/server/pkg/domain"
	"github.com/fastygo/server/pkg/ports"
)

func (m *Module) handleModelPromote(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		ModelID string `json:"modelId"`
		Demote  bool   `json:"demote"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil || strings.TrimSpace(in.ModelID) == "" {
		return nil, fmt.Errorf("%w: modelId is required", domain.ErrValidation)
	}
	rec, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColModels, in.ModelID)
	if err != nil {
		return nil, err
	}
	out, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColModels, rec.ID, map[string]any{
		"promoted": !in.Demote,
	}, rec.Version)
	if err != nil {
		return nil, err
	}
	return map[string]any{"record": out}, nil
}

func (m *Module) handleExportCreate(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		ModelID string `json:"modelId"`
		Path    string `json:"path"`
		SHA256  string `json:"sha256"`
		Status  string `json:"status"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil || strings.TrimSpace(in.ModelID) == "" {
		return nil, fmt.Errorf("%w: modelId is required", domain.ErrValidation)
	}
	if _, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColModels, in.ModelID); err != nil {
		return nil, err
	}
	st := in.Status
	if st == "" {
		st = "pending"
	}
	rec, err := m.svc.CreateRecord(ctx, req.Principal, req.DatasetID, ColExports, "", map[string]any{
		"modelId": in.ModelID,
		"format":  "gguf_q8_0",
		"path":    in.Path,
		"status":  st,
		"sha256":  in.SHA256,
	})
	if err != nil {
		return nil, err
	}
	return map[string]any{"record": rec}, nil
}

func (m *Module) handleBundleCreate(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		Name        string   `json:"name"`
		ModelID     string   `json:"modelId"`
		ExportID    string   `json:"exportId"`
		DatasetIDs  []string `json:"datasetIds"`
		EvalSuiteID string   `json:"evalSuiteId"`
		Path        string   `json:"path"`
		Harness     any      `json:"harness"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil || strings.TrimSpace(in.ModelID) == "" {
		return nil, fmt.Errorf("%w: modelId is required", domain.ErrValidation)
	}
	model, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColModels, in.ModelID)
	if err != nil {
		return nil, err
	}
	name := in.Name
	if name == "" {
		name = "bundle-" + in.ModelID
	}
	var recipe any
	if runID := asString(model.Data["runId"]); runID != "" {
		if run, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColRuns, runID); err == nil {
			recipe = run.Data["recipe"]
		}
	}
	rec, err := m.svc.CreateRecord(ctx, req.Principal, req.DatasetID, ColBundles, "", map[string]any{
		"name":        name,
		"modelId":     in.ModelID,
		"exportId":    in.ExportID,
		"datasetIds":  in.DatasetIDs,
		"evalSuiteId": in.EvalSuiteID,
		"recipe":      recipe,
		"harness":     in.Harness,
		"path":        in.Path,
		"status":      "succeeded",
	})
	if err != nil {
		return nil, err
	}
	return map[string]any{"record": rec}, nil
}
