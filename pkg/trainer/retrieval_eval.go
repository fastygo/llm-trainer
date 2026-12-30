package trainer

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/fastygo/llm-trainer/pkg/retrieval"
	"github.com/fastygo/server/pkg/domain"
	"github.com/fastygo/server/pkg/ports"
)

// DefaultEmbeddingPromoteDelta is the minimum MRR@10 improvement over the base model.
const DefaultEmbeddingPromoteDelta = 0.01

func (m *Module) handleEvalRetrieval(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		DatasetID        string               `json:"datasetId"`
		ModelID          string               `json:"modelId"`
		BaseModelID      string               `json:"baseModelId"`
		K                int                  `json:"k"`
		Split            string               `json:"split"`
		Threshold        float64              `json:"threshold"`
		CandidateVectors map[string][]float64 `json:"candidateVectors"`
		BaseVectors      map[string][]float64 `json:"baseVectors"`
		Name             string               `json:"name"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil {
		return nil, fmt.Errorf("%w: invalid eval.retrieval payload", domain.ErrValidation)
	}
	if strings.TrimSpace(in.DatasetID) == "" {
		return nil, fmt.Errorf("%w: datasetId is required", domain.ErrValidation)
	}
	if len(in.CandidateVectors) == 0 {
		return nil, fmt.Errorf("%w: candidateVectors are required (in-memory cosine; no vector DB)", domain.ErrValidation)
	}
	k := in.K
	if k <= 0 {
		k = 10
	}
	split := in.Split
	if split == "" {
		split = "validation"
	}
	items, err := m.queryAll(ctx, req.Principal, req.DatasetID, ColDatasetItems, map[string]string{"datasetId": in.DatasetID})
	if err != nil {
		return nil, err
	}
	corpus, queries, err := retrievalCorpus(items)
	if err != nil {
		return nil, err
	}
	var held []retrievalQuery
	for _, q := range queries {
		sp := asString(q.Item.Data["split"])
		if sp == "" {
			sp = SplitTrain
		}
		if sp == split || (split == "heldout" && (sp == SplitHoldoutEval || sp == "validation" || sp == "test")) {
			held = append(held, q)
		}
	}
	if len(held) == 0 {
		return nil, fmt.Errorf("%w: no retrieval queries in split %s", domain.ErrValidation, split)
	}

	cand := evalVectors(held, corpus, in.CandidateVectors, k)
	threshold := DefaultEmbeddingPromoteDelta
	if in.ModelID != "" {
		if model, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColModels, in.ModelID); err == nil {
			if v := recipePromoteThreshold(ctx, m, req.Principal, req.DatasetID, model); v > 0 && v < 0.5 {
				threshold = v
			}
		}
	}
	if in.Threshold > 0 && in.Threshold < 0.5 {
		threshold = in.Threshold
	}

	summary := ArenaSummary{
		Kind:      "retrieval",
		Judge:     "cosine",
		Threshold: threshold,
		RecallAtK: cand.RecallAtK,
		MRR10:     cand.MRR10,
		NDCG10:    cand.NDCG10,
		HoldoutN:  cand.Queries,
		Mean:      cand.MRR10,
		K:         k,
	}
	if len(in.BaseVectors) > 0 {
		base := evalVectors(held, corpus, in.BaseVectors, k)
		summary.BaseMRR10 = base.MRR10
		summary.BaseRecallAtK = base.RecallAtK
		summary.BaseNDCG10 = base.NDCG10
		summary.BaseModelID = in.BaseModelID
		summary.BeatsBase = retrieval.Beats(cand, base, threshold)
		summary.Passed = summary.BeatsBase
	} else {
		summary.Passed = false
	}

	suiteID, err := m.ensureRetrievalSuite(ctx, req.Principal, req.DatasetID)
	if err != nil {
		return nil, err
	}
	name := in.Name
	if name == "" {
		name = "retrieval-" + in.DatasetID
	}
	exp, err := m.svc.CreateRecord(ctx, req.Principal, req.DatasetID, ColExperiments, "", map[string]any{
		"name":    name,
		"suiteId": suiteID,
		"modelId": in.ModelID,
		"status":  map[bool]string{true: "succeeded", false: "failed"}[summary.Passed],
		"summary": summary,
	})
	if err != nil {
		return nil, err
	}
	summary.Experiment = exp.ID
	if _, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColExperiments, exp.ID, map[string]any{
		"summary": summary,
	}, exp.Version); err != nil {
		return nil, err
	}
	if in.ModelID != "" {
		model, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColModels, in.ModelID)
		if err != nil {
			return nil, err
		}
		if _, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColModels, model.ID, map[string]any{
			"evalSummary": summary,
		}, model.Version); err != nil {
			return nil, err
		}
	}
	return map[string]any{
		"experimentId": exp.ID,
		"summary":      summary,
		"passed":       summary.Passed,
		"metrics":      cand,
	}, nil
}

func (m *Module) ensureRetrievalSuite(ctx context.Context, p domain.Principal, datasetID string) (string, error) {
	const id = "retrieval-eval"
	if _, err := m.svc.GetRecord(ctx, p, datasetID, ColEvalSuites, id); err == nil {
		return id, nil
	}
	if _, err := m.svc.CreateRecord(ctx, p, datasetID, ColEvalSuites, id, map[string]any{
		"name": "retrieval-eval", "status": "active",
	}); err != nil {
		if _, getErr := m.svc.GetRecord(ctx, p, datasetID, ColEvalSuites, id); getErr == nil {
			return id, nil
		}
		return "", err
	}
	return id, nil
}

func evalVectors(queries []retrievalQuery, corpus []retrieval.Passage, vectors map[string][]float64, k int) retrieval.Metrics {
	var ev []retrieval.QueryEval
	for _, q := range queries {
		qv, ok := vectors[q.QueryID]
		if !ok {
			qv = vectors[q.RecordID]
		}
		if len(qv) == 0 {
			ev = append(ev, retrieval.QueryEval{Relevant: q.PositiveIDs})
			continue
		}
		hits := retrieval.RankBruteForce(qv, corpus, vectors, k)
		ev = append(ev, retrieval.QueryEval{Relevant: q.PositiveIDs, Hits: hits})
	}
	return retrieval.Evaluate(ev, k)
}
