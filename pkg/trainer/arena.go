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

// ArenaSummary is stored on the experiment and copied onto the model at promote.
type ArenaSummary struct {
	Passed     bool               `json:"passed"`
	Threshold  float64            `json:"threshold"`
	Mean       float64            `json:"mean"`
	Judge      string             `json:"judge"`
	HoldoutN   int                `json:"holdoutN"`
	UnseenN    int                `json:"unseenN"`
	BySplit    map[string]float64 `json:"bySplit"`
	Experiment string             `json:"experimentId,omitempty"`
}

func (m *Module) handleEvalArena(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		SuiteID      string            `json:"suiteId"`
		ModelID      string            `json:"modelId"`
		RunID        string            `json:"runId"`
		Name         string            `json:"name"`
		Threshold    float64           `json:"threshold"`
		Outputs      map[string]string `json:"outputs"`
		Splits       []string          `json:"splits"`
		JudgeName    string            `json:"judge"`
		CreateScores bool              `json:"createScores"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil {
		return nil, fmt.Errorf("%w: invalid eval.arena payload", domain.ErrValidation)
	}
	if strings.TrimSpace(in.SuiteID) == "" {
		return nil, fmt.Errorf("%w: suiteId is required", domain.ErrValidation)
	}
	if _, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColEvalSuites, in.SuiteID); err != nil {
		return nil, err
	}
	threshold := in.Threshold
	if threshold <= 0 {
		threshold = DefaultPromoteThreshold
	}
	splits := in.Splits
	if len(splits) == 0 {
		splits = []string{SplitHoldoutEval, SplitUnseen}
	}
	page, err := m.svc.QueryRecords(ctx, req.Principal, req.DatasetID, ColEvalCases, domain.Query{
		Filter: map[string]string{"suiteId": in.SuiteID},
		Limit:  500,
	})
	if err != nil {
		return nil, err
	}
	wanted := map[string]bool{}
	for _, s := range splits {
		wanted[s] = true
	}
	name := in.Name
	if name == "" {
		name = "arena-" + in.SuiteID
	}
	exp, err := m.svc.CreateRecord(ctx, req.Principal, req.DatasetID, ColExperiments, "", map[string]any{
		"name":    name,
		"suiteId": in.SuiteID,
		"modelId": in.ModelID,
		"runId":   in.RunID,
		"status":  "running",
	})
	if err != nil {
		return nil, err
	}

	sumBySplit := map[string]float64{}
	nBySplit := map[string]int{}
	var values []float64
	createScores := in.CreateScores
	if !createScores && in.Outputs == nil {
		createScores = true
	}
	for _, cas := range page.Records {
		split := asString(cas.Data["split"])
		if !wanted[split] {
			continue
		}
		output := ""
		if in.Outputs != nil {
			output = in.Outputs[cas.ID]
		} else {
			output = asString(cas.Data["expected"])
		}
		axis := asString(cas.Data["axis"])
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
		sc, err := m.judge.Score(ctx, judge.Request{
			Axis:     axis,
			Input:    asString(cas.Data["input"]),
			Expected: asString(cas.Data["expected"]),
			Output:   output,
			Context:  ctxDocs,
		})
		if err != nil {
			return nil, err
		}
		values = append(values, sc.Value)
		sumBySplit[split] += sc.Value
		nBySplit[split]++
		if createScores {
			if _, err := m.svc.CreateRecord(ctx, req.Principal, req.DatasetID, ColScores, "", map[string]any{
				"experimentId": exp.ID,
				"caseId":       cas.ID,
				"axis":         sc.Axis,
				"value":        sc.Value,
				"explanation":  sc.Explanation,
				"judge":        sc.Judge,
			}); err != nil {
				return nil, err
			}
		}
	}

	bySplit := map[string]float64{}
	for split, n := range nBySplit {
		if n > 0 {
			bySplit[split] = round2(sumBySplit[split] / float64(n))
		}
	}
	mean := 0.0
	if len(values) > 0 {
		var s float64
		for _, v := range values {
			s += v
		}
		mean = round2(s / float64(len(values)))
	}
	holdoutN := nBySplit[SplitHoldoutEval]
	unseenN := nBySplit[SplitUnseen]
	passed := mean >= threshold && holdoutN > 0 && unseenN > 0
	summary := ArenaSummary{
		Passed:     passed,
		Threshold:  threshold,
		Mean:       mean,
		Judge:      m.judge.Name(),
		HoldoutN:   holdoutN,
		UnseenN:    unseenN,
		BySplit:    bySplit,
		Experiment: exp.ID,
	}
	status := "succeeded"
	if !passed {
		status = "failed"
	}
	if _, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColExperiments, exp.ID, map[string]any{
		"status":  status,
		"summary": summary,
	}, exp.Version); err != nil {
		return nil, err
	}
	if in.ModelID != "" {
		if model, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColModels, in.ModelID); err == nil {
			_, _ = m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColModels, model.ID, map[string]any{
				"evalSummary": summary,
			}, model.Version)
		}
	}
	return map[string]any{
		"experimentId": exp.ID,
		"summary":      summary,
		"passed":       passed,
	}, nil
}

func (m *Module) latestArenaPassed(ctx context.Context, p domain.Principal, datasetID, modelID string) (*ArenaSummary, error) {
	if modelID == "" {
		return nil, nil
	}
	model, err := m.svc.GetRecord(ctx, p, datasetID, ColModels, modelID)
	if err != nil {
		return nil, err
	}
	if raw, ok := model.Data["evalSummary"]; ok && raw != nil {
		if s := summaryFromAny(raw); s != nil {
			return s, nil
		}
	}
	page, err := m.svc.QueryRecords(ctx, p, datasetID, ColExperiments, domain.Query{
		Filter: map[string]string{"modelId": modelID},
		Limit:  50,
	})
	if err != nil {
		return nil, err
	}
	for i := len(page.Records) - 1; i >= 0; i-- {
		if s := summaryFromAny(page.Records[i].Data["summary"]); s != nil {
			return s, nil
		}
	}
	return nil, nil
}

func summaryFromAny(v any) *ArenaSummary {
	if v == nil {
		return nil
	}
	switch t := v.(type) {
	case ArenaSummary:
		return &t
	case *ArenaSummary:
		return t
	}
	b, err := json.Marshal(v)
	if err != nil {
		return nil
	}
	var s ArenaSummary
	if err := json.Unmarshal(b, &s); err != nil {
		return nil
	}
	return &s
}
