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
		if err := m.generationPromoteReady(ctx, req.Principal, req.DatasetID, rec); err != nil {
			return nil, err
		}
		summary, err := m.latestArenaPassed(ctx, req.Principal, req.DatasetID, in.ModelID)
		if err != nil {
			return nil, err
		}
		if err := m.guardPromote(summary); err != nil {
			return nil, err
		}
		channel := asString(rec.Data["channel"])
		if channel == "" {
			channel = "default"
		}
		if err := m.demoteChannel(ctx, req.Principal, req.DatasetID, channel, rec.ID); err != nil {
			return nil, err
		}
		out, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColModels, rec.ID, map[string]any{
			"promoted":    true,
			"channel":     channel,
			"promotedAt":  m.clock().Format("2006-01-02T15:04:05Z"),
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
		Format  string `json:"format"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil || strings.TrimSpace(in.ModelID) == "" {
		return nil, fmt.Errorf("%w: modelId is required", domain.ErrValidation)
	}
	model, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColModels, in.ModelID)
	if err != nil {
		return nil, err
	}
	format := strings.ToLower(strings.TrimSpace(in.Format))
	var run domain.Record
	if runID := asString(model.Data["runId"]); runID != "" {
		if rec, rerr := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColRuns, runID); rerr == nil {
			run = rec
		}
	}
	if format == "" {
		format = "gguf_q8_0"
	}
	if format != "onnx" && format != "gguf_q8_0" {
		return nil, fmt.Errorf("%w: format must be gguf_q8_0 (primary) or onnx (optional/secondary embeddings)", domain.ErrValidation)
	}
	if !m.isEmbeddingModel(ctx, req.Principal, req.DatasetID, model) && !asBool(model.Data["merged"]) {
		return nil, fmt.Errorf("%w: generation export requires a merged Q8_0 model (trainer.adapters.merge)", domain.ErrValidation)
	}
	if format == "gguf_q8_0" {
		base, preset := asString(model.Data["baseModel"]), ""
		raw, _ := json.Marshal(run.Data["recipe"])
		var rec Recipe
		if json.Unmarshal(raw, &rec) == nil {
			if rec.BaseModel != "" {
				base = rec.BaseModel
			}
			preset = rec.Preset
		}
		if err := gateGgufConvert(base, preset); err != nil {
			return nil, err
		}
	}
	st := in.Status
	if st == "" {
		st = "pending"
	}
	rec, err := m.svc.CreateRecord(ctx, req.Principal, req.DatasetID, ColExports, "", map[string]any{
		"modelId": in.ModelID,
		"format":  format,
		"path":    in.Path,
		"status":  st,
		"sha256":  in.SHA256,
	})
	if err != nil {
		return nil, err
	}
	return map[string]any{"record": rec}, nil
}

func (m *Module) handleModelRollback(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		ModelID string `json:"modelId"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil || strings.TrimSpace(in.ModelID) == "" {
		return nil, fmt.Errorf("%w: modelId is required", domain.ErrValidation)
	}
	return m.handleModelPromote(ctx, ports.ActionRequest{
		Principal: req.Principal,
		DatasetID: req.DatasetID,
		Input:     req.Input,
	})
}

func (m *Module) guardPromote(summary *ArenaSummary) error {
	if summary != nil && summary.CallerVectors {
		return fmt.Errorf("%w: caller-supplied vectors cannot promote; the trainer must encode the held-out split", domain.ErrValidation)
	}
	if summary != nil && summary.CallerThreshold {
		return fmt.Errorf("%w: promote threshold must come from the run recipe, not the eval caller", domain.ErrValidation)
	}
	if summary != nil && (summary.StubJudge || summary.Judge == "stub") {
		return fmt.Errorf("%w: stub judge cannot promote a model", domain.ErrValidation)
	}
	if summary != nil && summary.ReferenceLeak {
		return fmt.Errorf("%w: promote refused: arena scored reference answers", domain.ErrValidation)
	}
	if summary == nil || !summary.Passed {
		if summary != nil && summary.Kind == "retrieval" {
			return fmt.Errorf("%w: promote requires the candidate embedding to beat the base model on MRR@10 (delta %.2f)", domain.ErrValidation, DefaultEmbeddingPromoteDelta)
		}
		return fmt.Errorf("%w: promote requires a passing eval.arena on holdout_eval and unseen (threshold %.2f)", domain.ErrValidation, DefaultPromoteThreshold)
	}
	if summary.Kind == "retrieval" && !summary.BeatsBase {
		return fmt.Errorf("%w: promote requires the candidate embedding to beat the base model", domain.ErrValidation)
	}
	return nil
}

func (m *Module) demoteChannel(ctx context.Context, p domain.Principal, datasetID, channel, keepID string) error {
	page, err := m.svc.QueryRecords(ctx, p, datasetID, ColModels, domain.Query{
		Filter: map[string]string{"promoted": "true"},
		Limit:  100,
	})
	if err != nil {
		return err
	}
	for _, rec := range page.Records {
		if rec.ID == keepID {
			continue
		}
		ch := asString(rec.Data["channel"])
		if ch == "" {
			ch = "default"
		}
		if ch != channel {
			continue
		}
		if _, err := m.svc.PatchRecord(ctx, p, datasetID, ColModels, rec.ID, map[string]any{"promoted": false}, rec.Version); err != nil {
			return err
		}
	}
	return nil
}
