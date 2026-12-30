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
	if !in.Demote {
		summary, err := m.latestArenaPassed(ctx, req.Principal, req.DatasetID, in.ModelID)
		if err != nil {
			return nil, err
		}
		if summary == nil || !summary.Passed {
			return nil, fmt.Errorf("%w: promote requires a passing eval.arena on holdout_eval and unseen (threshold %.2f)", domain.ErrValidation, DefaultPromoteThreshold)
		}
		out, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColModels, rec.ID, map[string]any{
			"promoted":    true,
			"evalSummary": summary,
		}, rec.Version)
		if err != nil {
			return nil, err
		}
		return map[string]any{"record": out, "eval": summary}, nil
	}
	out, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColModels, rec.ID, map[string]any{
		"promoted": false,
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
