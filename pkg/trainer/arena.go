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
	Passed          bool               `json:"passed"`
	Threshold       float64            `json:"threshold"`
	Mean            float64            `json:"mean"`
	Judge           string             `json:"judge"`
	HoldoutN        int                `json:"holdoutN"`
	UnseenN         int                `json:"unseenN"`
	BySplit         map[string]float64 `json:"bySplit"`
	Experiment      string             `json:"experimentId,omitempty"`
	ReferenceLeak   bool               `json:"referenceLeak"`
	StubJudge       bool               `json:"stubJudge"`
	Matrix          []map[string]any   `json:"matrix,omitempty"`
	Kind            string             `json:"kind,omitempty"`
	K               int                `json:"k,omitempty"`
	RecallAtK       float64            `json:"recallAtK,omitempty"`
	MRR10           float64            `json:"mrrAt10,omitempty"`
	NDCG10          float64            `json:"ndcgAt10,omitempty"`
	BaseMRR10       float64            `json:"baseMrrAt10,omitempty"`
	BaseRecallAtK   float64            `json:"baseRecallAtK,omitempty"`
	BaseNDCG10      float64            `json:"baseNdcgAt10,omitempty"`
	BeatsBase       bool               `json:"beatsBase,omitempty"`
	BaseModelID     string             `json:"baseModelId,omitempty"`
	CallerVectors   bool               `json:"callerVectors,omitempty"`
	CallerThreshold bool               `json:"callerThreshold,omitempty"`
	Diagnostic      bool               `json:"diagnostic,omitempty"`
	Quant           string             `json:"quant,omitempty"`
	ArtifactSHA256  string             `json:"artifactSha256,omitempty"`
	FP32MRR10       float64            `json:"fp32MrrAt10,omitempty"`
	FP32RecallAtK   float64            `json:"fp32RecallAtK,omitempty"`
	FP32NDCG10      float64            `json:"fp32NdcgAt10,omitempty"`
	Q8DeltaMRR      float64            `json:"q8DeltaMrr,omitempty"`
	Q8DeltaRecall   float64            `json:"q8DeltaRecall,omitempty"`
	Q8DeltaNDCG     float64            `json:"q8DeltaNdcg,omitempty"`
	Q8RegressionOK  bool               `json:"q8RegressionOk"`
	EvalMode        string             `json:"evalMode,omitempty"`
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
		EvalMode     string            `json:"evalMode"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil {
		return nil, fmt.Errorf("%w: invalid eval.arena payload", domain.ErrValidation)
	}
	if strings.TrimSpace(in.SuiteID) == "" {
		return nil, fmt.Errorf("%w: suiteId is required", domain.ErrValidation)
	}
	if err := gateJudgeName(in.JudgeName); err != nil {
		return nil, err
	}
	if _, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColEvalSuites, in.SuiteID); err != nil {
		return nil, err
	}
	threshold := DefaultPromoteThreshold
	if in.ModelID != "" {
		if model, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColModels, in.ModelID); err == nil {
			if v := recipePromoteThreshold(ctx, m, req.Principal, req.DatasetID, model); v > 0 {
				threshold = v
			}
		}
	}
	if in.Threshold > 0 && domain.CanOn(req.Principal, req.DatasetID, CapApprove) {
		threshold = in.Threshold
	}
	splits := in.Splits
	if len(splits) == 0 {
		splits = []string{SplitHoldoutEval, SplitUnseen}
	}
	cases, err := m.queryAll(ctx, req.Principal, req.DatasetID, ColEvalCases, map[string]string{"suiteId": in.SuiteID})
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
	gen := m.generator
	if gen == nil {
		gen = UniqueStubGenerator{}
	}
	referenceLeak := false
	stubJudge := false
	var matrix []map[string]any
	for _, cas := range cases {
		split := asString(cas.Data["split"])
		if !wanted[split] {
			continue
		}
		axis := asString(cas.Data["axis"])
		if axis == "" {
			axis = judge.AxisClarity
		}
		ctxDocs := contextDocs(cas.Data["context"])
		expected := asString(cas.Data["expected"])
		input := asString(cas.Data["input"])

		human, ok, err := m.latestHumanScore(ctx, req.Principal, req.DatasetID, cas.ID)
		if err != nil {
			return nil, err
		}
		if ok {
			values = append(values, human.Value)
			sumBySplit[split] += human.Value
			nBySplit[split]++
			matrix = append(matrix, map[string]any{
				"caseId": cas.ID, "modelId": in.ModelID, "split": split,
				"judge": judge.HumanName, "value": human.Value,
			})
			continue
		}
		if split == SplitHoldoutEval {
			continue
		}

		output := ""
		if in.Outputs != nil {
			output = in.Outputs[cas.ID]
		}
		if output == "" {
			mid := in.ModelID
			if mid == "" {
				mid = "unknown"
			}
			generated, gerr := gen.Generate(mid, input, ctxDocs)
			if gerr != nil {
				return nil, gerr
			}
			output = generated
		}
		if expected != "" && strings.EqualFold(strings.TrimSpace(output), strings.TrimSpace(expected)) {
			referenceLeak = true
		}
		sc, err := m.judge.Score(ctx, judge.Request{
			Axis:     axis,
			Input:    input,
			Expected: expected,
			Output:   output,
			Context:  ctxDocs,
		})
		if err != nil {
			return nil, err
		}
		if sc.Judge == judge.StubName {
			stubJudge = true
		}
		values = append(values, sc.Value)
		sumBySplit[split] += sc.Value
		nBySplit[split]++
		matrix = append(matrix, map[string]any{
			"caseId": cas.ID, "modelId": in.ModelID, "split": split,
			"output": output, "value": sc.Value, "judge": sc.Judge,
		})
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
	passed := mean >= threshold && holdoutN > 0 && unseenN > 0 && !referenceLeak && !stubJudge
	judgeName := m.judge.Name()
	if !stubJudge && allHumanMatrix(matrix) {
		judgeName = judge.HumanName
	}
	summary := ArenaSummary{
		Passed:        passed,
		Threshold:     threshold,
		Mean:          mean,
		Judge:         judgeName,
		HoldoutN:      holdoutN,
		UnseenN:       unseenN,
		BySplit:       bySplit,
		Experiment:    exp.ID,
		ReferenceLeak: referenceLeak,
		StubJudge:     stubJudge,
		Matrix:        matrix,
		EvalMode:      in.EvalMode,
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
		model, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColModels, in.ModelID)
		if err != nil {
			return nil, fmt.Errorf("save arena on model: %w", err)
		}
		if _, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColModels, model.ID, map[string]any{
			"evalSummary": summary,
		}, model.Version); err != nil {
			return nil, err
		}
	}
	return map[string]any{
		"experimentId":   exp.ID,
		"summary":        summary,
		"passed":         passed,
		"candidateBases": candidateBasesPayload(),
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

func (m *Module) latestHumanScore(ctx context.Context, p domain.Principal, datasetID, caseID string) (judge.Score, bool, error) {
	page, err := m.svc.QueryRecords(ctx, p, datasetID, ColScores, domain.Query{
		Filter: map[string]string{"caseId": caseID},
		Limit:  100,
	})
	if err != nil {
		return judge.Score{}, false, err
	}
	for i := len(page.Records) - 1; i >= 0; i-- {
		rec := page.Records[i]
		if asString(rec.Data["judge"]) != judge.HumanName {
			continue
		}
		return judge.Score{
			Axis:        asString(rec.Data["axis"]),
			Value:       asFloat64(rec.Data["value"]),
			Explanation: asString(rec.Data["explanation"]),
			Judge:       judge.HumanName,
		}, true, nil
	}
	return judge.Score{}, false, nil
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

func contextDocs(raw any) []string {
	arr, ok := raw.([]any)
	if !ok {
		return nil
	}
	out := make([]string, 0, len(arr))
	for _, v := range arr {
		out = append(out, fmt.Sprint(v))
	}
	return out
}

func allHumanMatrix(matrix []map[string]any) bool {
	if len(matrix) == 0 {
		return false
	}
	for _, row := range matrix {
		if asString(row["judge"]) != judge.HumanName {
			return false
		}
	}
	return true
}

func recipePromoteThreshold(ctx context.Context, m *Module, p domain.Principal, datasetID string, model domain.Record) float64 {
	runID := asString(model.Data["runId"])
	if runID == "" {
		return 0
	}
	run, err := m.svc.GetRecord(ctx, p, datasetID, ColRuns, runID)
	if err != nil {
		return 0
	}
	raw, _ := json.Marshal(run.Data["recipe"])
	var r Recipe
	if err := json.Unmarshal(raw, &r); err != nil {
		return 0
	}
	return r.PromoteThreshold
}
