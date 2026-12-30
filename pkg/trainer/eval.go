package trainer

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/fastygo/llm-trainer/pkg/judge"
	"github.com/fastygo/server/pkg/domain"
	"github.com/fastygo/server/pkg/ports"
)

func (m *Module) handleEvalScore(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		ExperimentID string `json:"experimentId"`
		CaseID       string `json:"caseId"`
		Output       string `json:"output"`
		Axis         string `json:"axis"`
		CreateScore  bool   `json:"createScore"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil {
		return nil, fmt.Errorf("%w: invalid eval.score payload", domain.ErrValidation)
	}
	if strings.TrimSpace(in.CaseID) == "" {
		return nil, fmt.Errorf("%w: caseId is required", domain.ErrValidation)
	}
	cas, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColEvalCases, in.CaseID)
	if err != nil {
		return nil, err
	}
	axis := in.Axis
	if axis == "" {
		axis = asString(cas.Data["axis"])
	}
	if axis == "" {
		axis = judge.AxisClarity
	}
	var ctxDocs []string
	if raw, ok := cas.Data["context"]; ok {
		if arr, ok := raw.([]any); ok {
			for _, v := range arr {
				ctxDocs = append(ctxDocs, fmt.Sprint(v))
			}
		}
	}
	score, err := m.judge.Score(ctx, judge.Request{
		Axis:     axis,
		Input:    asString(cas.Data["input"]),
		Expected: asString(cas.Data["expected"]),
		Output:   in.Output,
		Context:  ctxDocs,
	})
	if err != nil {
		return nil, err
	}
	out := map[string]any{"score": score}
	if in.CreateScore && in.ExperimentID != "" {
		rec, err := m.svc.CreateRecord(ctx, req.Principal, req.DatasetID, ColScores, "", map[string]any{
			"experimentId": in.ExperimentID,
			"caseId":       in.CaseID,
			"axis":         score.Axis,
			"value":        score.Value,
			"explanation":  score.Explanation,
			"judge":        score.Judge,
		})
		if err != nil {
			return nil, err
		}
		out["record"] = rec
	}
	return out, nil
}

func (m *Module) handleEvalHumanScore(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		ExperimentID string  `json:"experimentId"`
		CaseID       string  `json:"caseId"`
		Axis         string  `json:"axis"`
		Value        float64 `json:"value"`
		Explanation  string  `json:"explanation"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil || strings.TrimSpace(in.CaseID) == "" {
		return nil, fmt.Errorf("%w: caseId is required", domain.ErrValidation)
	}
	if in.Value < 0 || in.Value > 1 {
		return nil, fmt.Errorf("%w: value must be between 0 and 1", domain.ErrValidation)
	}
	cas, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColEvalCases, in.CaseID)
	if err != nil {
		return nil, err
	}
	axis := in.Axis
	if axis == "" {
		axis = asString(cas.Data["axis"])
	}
	if axis == "" {
		axis = judge.AxisClarity
	}
	h := judge.Human{Value: in.Value, Explanation: in.Explanation}
	sc, err := h.Score(ctx, judge.Request{Axis: axis, Input: asString(cas.Data["input"])})
	if err != nil {
		return nil, err
	}
	expID := in.ExperimentID
	if expID == "" {
		expID = "human-holdout"
	}
	rec, err := m.svc.CreateRecord(ctx, req.Principal, req.DatasetID, ColScores, "", map[string]any{
		"experimentId": expID,
		"caseId":       in.CaseID,
		"axis":         sc.Axis,
		"value":        sc.Value,
		"explanation":  sc.Explanation,
		"judge":        judge.HumanName,
	})
	if err != nil {
		return nil, err
	}
	return map[string]any{"record": rec, "score": sc}, nil
}
