package trainer

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/fastygo/llm-trainer/pkg/judge"
	"github.com/fastygo/server/pkg/domain"
	"github.com/fastygo/server/pkg/ports"
)

func (m *Module) handleEvalReviewerQueue(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		SuiteID string `json:"suiteId"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil || strings.TrimSpace(in.SuiteID) == "" {
		return nil, fmt.Errorf("%w: suiteId is required", domain.ErrValidation)
	}
	if _, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColEvalSuites, in.SuiteID); err != nil {
		return nil, err
	}
	cases, err := m.queryAll(ctx, req.Principal, req.DatasetID, ColEvalCases, map[string]string{"suiteId": in.SuiteID})
	if err != nil {
		return nil, err
	}
	var pending []map[string]any
	for _, cas := range cases {
		if asString(cas.Data["split"]) != SplitHoldoutEval {
			continue
		}
		_, ok, err := m.latestHumanScore(ctx, req.Principal, req.DatasetID, cas.ID)
		if err != nil {
			return nil, err
		}
		if ok {
			continue
		}
		pending = append(pending, map[string]any{
			"caseId":   cas.ID,
			"input":    cas.Data["input"],
			"expected": cas.Data["expected"],
			"axis":     cas.Data["axis"],
			"split":    cas.Data["split"],
		})
	}
	if pending == nil {
		pending = []map[string]any{}
	}
	return map[string]any{"suiteId": in.SuiteID, "pending": pending, "count": len(pending)}, nil
}

func (m *Module) handleEvalPairwise(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		CaseID     string `json:"caseId"`
		ModelAID   string `json:"modelAId"`
		ModelBID   string `json:"modelBId"`
		Preference string `json:"preference"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil || strings.TrimSpace(in.CaseID) == "" {
		return nil, fmt.Errorf("%w: caseId is required", domain.ErrValidation)
	}
	if strings.TrimSpace(in.ModelAID) == "" || strings.TrimSpace(in.ModelBID) == "" {
		return nil, fmt.Errorf("%w: modelAId and modelBId are required", domain.ErrValidation)
	}
	cas, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColEvalCases, in.CaseID)
	if err != nil {
		return nil, err
	}
	if _, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColModels, in.ModelAID); err != nil {
		return nil, err
	}
	if _, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColModels, in.ModelBID); err != nil {
		return nil, err
	}
	gen := m.generator
	if gen == nil {
		gen = UniqueStubGenerator{}
	}
	ctxDocs := contextDocs(cas.Data["context"])
	input := asString(cas.Data["input"])
	outA, err := gen.Generate(in.ModelAID, input, ctxDocs)
	if err != nil {
		return nil, err
	}
	outB, err := gen.Generate(in.ModelBID, input, ctxDocs)
	if err != nil {
		return nil, err
	}
	swap := pairwiseSwap(in.CaseID, in.ModelAID, in.ModelBID)
	leftModel, rightModel := in.ModelAID, in.ModelBID
	leftOut, rightOut := outA, outB
	if swap {
		leftModel, rightModel = in.ModelBID, in.ModelAID
		leftOut, rightOut = outB, outA
	}
	if strings.TrimSpace(in.Preference) == "" {
		return map[string]any{
			"caseId": in.CaseID,
			"left":   map[string]any{"label": "A", "output": leftOut},
			"right":  map[string]any{"label": "B", "output": rightOut},
			"note":   "Blind pair: labels A/B do not identify the model. Submit preference left, right, or tie.",
		}, nil
	}
	pref := strings.ToLower(strings.TrimSpace(in.Preference))
	if pref != "left" && pref != "right" && pref != "tie" {
		return nil, fmt.Errorf("%w: preference must be left, right, or tie", domain.ErrValidation)
	}
	winner := ""
	switch pref {
	case "left":
		winner = leftModel
	case "right":
		winner = rightModel
	}
	exp, err := m.svc.CreateRecord(ctx, req.Principal, req.DatasetID, ColExperiments, "", map[string]any{
		"name":    "pairwise-" + in.CaseID,
		"suiteId": asString(cas.Data["suiteId"]),
		"status":  "succeeded",
		"summary": map[string]any{
			"kind":       "pairwise",
			"caseId":     in.CaseID,
			"modelAId":   in.ModelAID,
			"modelBId":   in.ModelBID,
			"preference": pref,
			"winnerId":   winner,
			"blind":      true,
		},
	})
	if err != nil {
		return nil, err
	}
	return map[string]any{"record": exp, "winnerId": winner, "preference": pref}, nil
}

func (m *Module) handleEvalRAGCompare(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		CaseID  string `json:"caseId"`
		ModelID string `json:"modelId"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil || strings.TrimSpace(in.CaseID) == "" {
		return nil, fmt.Errorf("%w: caseId is required", domain.ErrValidation)
	}
	cas, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColEvalCases, in.CaseID)
	if err != nil {
		return nil, err
	}
	gen := m.generator
	if gen == nil {
		gen = UniqueStubGenerator{}
	}
	mid := in.ModelID
	if mid == "" {
		mid = "unknown"
	}
	ctxDocs := contextDocs(cas.Data["context"])
	input := asString(cas.Data["input"])
	expected := asString(cas.Data["expected"])
	axis := asString(cas.Data["axis"])
	if axis == "" {
		axis = judge.AxisClarity
	}
	withoutOut, err := gen.Generate(mid, input, nil)
	if err != nil {
		return nil, err
	}
	withOut, err := gen.Generate(mid, input, ctxDocs)
	if err != nil {
		return nil, err
	}
	withoutScore, err := m.judge.Score(ctx, judge.Request{Axis: axis, Input: input, Expected: expected, Output: withoutOut})
	if err != nil {
		return nil, err
	}
	withScore, err := m.judge.Score(ctx, judge.Request{Axis: axis, Input: input, Expected: expected, Output: withOut, Context: ctxDocs})
	if err != nil {
		return nil, err
	}
	return map[string]any{
		"caseId":  in.CaseID,
		"modelId": mid,
		"withoutRAG": map[string]any{
			"output": withoutOut,
			"score":  withoutScore,
		},
		"withRAG": map[string]any{
			"output":  withOut,
			"score":   withScore,
			"context": ctxDocs,
		},
	}, nil
}

func pairwiseSwap(caseID, a, b string) bool {
	sum := sha256.Sum256([]byte(caseID + "\n" + a + "\n" + b))
	return hex.EncodeToString(sum[:1])[1]%2 == 1
}
