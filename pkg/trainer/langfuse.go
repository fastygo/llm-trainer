package trainer

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/fastygo/llm-trainer/pkg/langfuse"
	"github.com/fastygo/server/pkg/domain"
	"github.com/fastygo/server/pkg/ports"
)

func (m *Module) handleLangfuseImport(ctx context.Context, req ports.ActionRequest) (any, error) {
	if m.langfuse == nil {
		return nil, fmt.Errorf("%w: LANGFUSE_HOST / LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY are not set", domain.ErrValidation)
	}
	var in struct {
		DatasetName string `json:"datasetName"`
	}
	_ = json.Unmarshal(req.Input, &in)
	datasets, err := m.langfuse.ListDatasets(ctx)
	if err != nil {
		return nil, err
	}
	imported := 0
	itemsN := 0
	for _, ds := range datasets {
		if in.DatasetName != "" && ds.Name != in.DatasetName {
			continue
		}
		if _, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColDatasets, ds.Name); err != nil {
			if _, err := m.svc.CreateRecord(ctx, req.Principal, req.DatasetID, ColDatasets, ds.Name, map[string]any{
				"name": ds.Name, "description": ds.Description, "status": "draft", "locale": "en",
			}); err != nil {
				return nil, err
			}
		}
		if _, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColEvalSuites, ds.Name); err != nil {
			if _, err := m.svc.CreateRecord(ctx, req.Principal, req.DatasetID, ColEvalSuites, ds.Name, map[string]any{
				"name": ds.Name, "status": "active", "description": ds.Description,
			}); err != nil {
				return nil, err
			}
		}
		items, err := m.langfuse.ListDatasetItems(ctx, ds.Name)
		if err != nil {
			return nil, err
		}
		for _, it := range items {
			input := strings.TrimSpace(string(it.Input))
			expected := strings.TrimSpace(string(it.ExpectedOutput))
			if _, err := m.svc.CreateRecord(ctx, req.Principal, req.DatasetID, ColEvalCases, it.ID, map[string]any{
				"suiteId":  ds.Name,
				"input":    input,
				"expected": expected,
				"axis":     "clarity",
				"split":    SplitHoldoutEval,
			}); err != nil {
				return nil, err
			}
			itemsN++
		}
		imported++
	}
	scores, err := m.langfuse.ListScores(ctx)
	if err != nil {
		return nil, err
	}
	scoreN := 0
	for _, sc := range scores {
		axis := sc.Name
		if !validAxis(axis) {
			axis = "clarity"
		}
		if _, err := m.svc.CreateRecord(ctx, req.Principal, req.DatasetID, ColScores, sc.ID, map[string]any{
			"experimentId": "langfuse",
			"caseId":       sc.TraceID,
			"axis":         axis,
			"value":        sc.Value,
			"explanation":  sc.Comment,
			"judge":        "langfuse",
		}); err != nil {
			return nil, err
		}
		scoreN++
	}
	return map[string]any{"datasets": imported, "items": itemsN, "scores": scoreN}, nil
}

func (m *Module) SetLangfuse(c *langfuse.Client) { m.langfuse = c }
