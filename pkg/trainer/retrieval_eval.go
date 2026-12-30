package trainer

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/fastygo/llm-trainer/pkg/embedder"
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
	callerVectors := len(in.CandidateVectors) > 0 || len(in.BaseVectors) > 0
	callerThreshold := in.Threshold != 0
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

	var model domain.Record
	stubRun := false
	adapterPath := ""
	basePath := strings.TrimSpace(in.BaseModelID)
	qPrefix, pPrefix := "", ""
	threshold := DefaultEmbeddingPromoteDelta
	if in.ModelID != "" {
		model, err = m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColModels, in.ModelID)
		if err != nil {
			return nil, err
		}
		adapterPath = asString(model.Data["adapterPath"])
		if rec, rerr := retrievalRecipe(ctx, m, req.Principal, req.DatasetID, model); rerr == nil {
			stubRun = rec.Stub
			if rec.BaseModel != "" {
				basePath = rec.BaseModel
			}
			qPrefix, pPrefix = rec.QueryPrefix, rec.PassagePrefix
			if rec.PromoteThreshold > 0 && rec.PromoteThreshold < 0.5 {
				threshold = rec.PromoteThreshold
			}
		}
	}

	var candVecs, baseVecs map[string][]float64
	if callerVectors {
		candVecs = in.CandidateVectors
		baseVecs = in.BaseVectors
	} else {
		if m.encoder == nil {
			return nil, fmt.Errorf("%w: retrieval eval requires a configured encoder (caller vectors are diagnostic-only and cannot promote)", domain.ErrValidation)
		}
		if strings.TrimSpace(in.ModelID) == "" || adapterPath == "" {
			return nil, fmt.Errorf("%w: modelId with an adapter path is required for trainer-computed retrieval eval", domain.ErrValidation)
		}
		if basePath == "" {
			return nil, fmt.Errorf("%w: recipe.baseModel is required to encode the base checkpoint", domain.ErrValidation)
		}
		encodeItems := retrievalEncodeItems(held, corpus, qPrefix, pPrefix)
		candVecs, err = m.encoder.Encode(ctx, adapterPath, encodeItems)
		if err != nil {
			return nil, fmt.Errorf("encode candidate: %w", err)
		}
		baseVecs, err = m.encoder.Encode(ctx, basePath, encodeItems)
		if err != nil {
			return nil, fmt.Errorf("encode base: %w", err)
		}
	}

	cand := evalVectors(held, corpus, candVecs, k)
	summary := ArenaSummary{
		Kind:            "retrieval",
		Judge:           "cosine",
		Threshold:       threshold,
		RecallAtK:       cand.RecallAtK,
		MRR10:           cand.MRR10,
		NDCG10:          cand.NDCG10,
		HoldoutN:        cand.Queries,
		Mean:            cand.MRR10,
		K:               k,
		CallerVectors:   callerVectors,
		CallerThreshold: callerThreshold,
		Diagnostic:      callerVectors,
		StubJudge:       stubRun,
		BaseModelID:     basePath,
	}
	if len(baseVecs) > 0 {
		base := evalVectors(held, corpus, baseVecs, k)
		summary.BaseMRR10 = base.MRR10
		summary.BaseRecallAtK = base.RecallAtK
		summary.BaseNDCG10 = base.NDCG10
		summary.BeatsBase = retrieval.Beats(cand, base, threshold)
	}
	promotable := !callerVectors && !callerThreshold && !stubRun
	summary.Passed = promotable && summary.BeatsBase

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
		"diagnostic":   summary.Diagnostic,
	}, nil
}

func retrievalRecipe(ctx context.Context, m *Module, p domain.Principal, datasetID string, model domain.Record) (Recipe, error) {
	runID := asString(model.Data["runId"])
	if runID == "" {
		return Recipe{}, fmt.Errorf("model has no runId")
	}
	run, err := m.svc.GetRecord(ctx, p, datasetID, ColRuns, runID)
	if err != nil {
		return Recipe{}, err
	}
	raw, _ := json.Marshal(run.Data["recipe"])
	var r Recipe
	if err := json.Unmarshal(raw, &r); err != nil {
		return Recipe{}, err
	}
	return r, nil
}

func retrievalEncodeItems(queries []retrievalQuery, corpus []retrieval.Passage, qPrefix, pPrefix string) []embedder.Item {
	seen := map[string]bool{}
	var items []embedder.Item
	for _, q := range queries {
		text := qPrefix + q.Text
		items = append(items, embedder.Item{ID: q.QueryID, Text: text, Role: "query"})
		if q.RecordID != "" && q.RecordID != q.QueryID {
			items = append(items, embedder.Item{ID: q.RecordID, Text: text, Role: "query"})
		}
	}
	for _, p := range corpus {
		if seen[p.ID] {
			continue
		}
		seen[p.ID] = true
		items = append(items, embedder.Item{ID: p.ID, Text: pPrefix + p.Text, Role: "passage"})
	}
	return items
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
