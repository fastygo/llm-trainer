package trainer

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/fastygo/llm-trainer/pkg/record"
	"github.com/fastygo/llm-trainer/pkg/retrieval"
	"github.com/fastygo/server/pkg/domain"
	"github.com/fastygo/server/pkg/ports"
)

func (m *Module) handleMineHardNegatives(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		DatasetID string               `json:"datasetId"`
		K         int                  `json:"k"`
		Method    string               `json:"method"`
		Vectors   map[string][]float64 `json:"vectors"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil || strings.TrimSpace(in.DatasetID) == "" {
		return nil, fmt.Errorf("%w: datasetId is required", domain.ErrValidation)
	}
	method := strings.ToLower(strings.TrimSpace(in.Method))
	if method == "" {
		method = "bm25"
	}
	if method != "bm25" && method != "model" {
		return nil, fmt.Errorf("%w: method must be bm25 or model", domain.ErrValidation)
	}
	if method == "model" && len(in.Vectors) == 0 {
		return nil, fmt.Errorf("%w: model mining requires vectors (trainer does not call a live embedder or vector DB)", domain.ErrValidation)
	}
	k := in.K
	if k <= 0 {
		k = 4
	}
	items, err := m.queryAll(ctx, req.Principal, req.DatasetID, ColDatasetItems, map[string]string{"datasetId": in.DatasetID})
	if err != nil {
		return nil, err
	}
	corpus, queries, err := retrievalCorpus(items)
	if err != nil {
		return nil, err
	}
	if len(queries) == 0 {
		return nil, fmt.Errorf("%w: no retrieval records to mine", domain.ErrValidation)
	}
	textByID := map[string]string{}
	var passages []retrieval.Passage
	for _, p := range corpus {
		textByID[p.ID] = p.Text
		passages = append(passages, p)
	}
	var idx *retrieval.BM25Index
	if method == "bm25" {
		idx = retrieval.NewBM25(passages)
	}
	updated := 0
	for _, q := range queries {
		exclude := map[string]bool{}
		for _, id := range q.PositiveIDs {
			exclude[id] = true
		}
		var hits []retrieval.Hit
		if method == "bm25" {
			hits = idx.Search(q.Text, k, exclude)
		} else {
			qv, ok := in.Vectors[q.QueryID]
			if !ok {
				qv = in.Vectors[q.RecordID]
			}
			if len(qv) == 0 {
				continue
			}
			hits = retrieval.RankBruteForce(qv, passages, in.Vectors, k+len(exclude)+8)
			filtered := hits[:0]
			for _, h := range hits {
				if exclude[h.ID] {
					continue
				}
				filtered = append(filtered, h)
				if len(filtered) >= k {
					break
				}
			}
			hits = filtered
		}
		negs := make([]record.Passage, 0, len(hits))
		for _, h := range hits {
			negs = append(negs, record.Passage{Text: textByID[h.ID], SourceID: h.ID})
		}
		if err := m.patchHardNegatives(ctx, req.Principal, req.DatasetID, q.Item, negs); err != nil {
			return nil, err
		}
		updated++
	}
	ver, err := m.publishDatasetVersion(ctx, req.Principal, req.DatasetID, in.DatasetID)
	if err != nil {
		return nil, err
	}
	return map[string]any{
		"updated":   updated,
		"method":    method,
		"k":         k,
		"versionId": ver.ID,
		"hash":      ver.Data["hash"],
		"record":    ver,
	}, nil
}

type retrievalQuery struct {
	Item        domain.Record
	RecordID    string
	QueryID     string
	Text        string
	PositiveIDs []string
}

func retrievalCorpus(items []domain.Record) ([]retrieval.Passage, []retrievalQuery, error) {
	var corpus []retrieval.Passage
	var queries []retrievalQuery
	seen := map[string]bool{}
	for _, rec := range items {
		if asString(rec.Data["type"]) != record.TypeRetrieval {
			continue
		}
		qtext := queryTextFromData(rec.Data["query"])
		if qtext == "" {
			qtext = queryTextFromPayload(rec.Data["payload"])
		}
		positives := passagesFromData(rec.Data["positives"])
		if len(positives) == 0 {
			positives = passagesFromPayload(rec.Data["payload"], "positives")
		}
		rid := asString(rec.Data["recordId"])
		if rid == "" {
			rid = rec.ID
		}
		var posIDs []string
		for i, p := range positives {
			id := p.SourceID
			if id == "" {
				id = rid + "#p" + itoa(i)
			}
			posIDs = append(posIDs, id)
			if !seen[id] {
				corpus = append(corpus, retrieval.Passage{ID: id, Text: p.Text})
				seen[id] = true
			}
		}
		negs := passagesFromData(rec.Data["hardNegatives"])
		if len(negs) == 0 {
			negs = passagesFromPayload(rec.Data["payload"], "hardNegatives")
		}
		for i, p := range negs {
			id := p.SourceID
			if id == "" {
				id = rid + "#n" + itoa(i)
			}
			if !seen[id] && p.Text != "" {
				corpus = append(corpus, retrieval.Passage{ID: id, Text: p.Text})
				seen[id] = true
			}
		}
		if qtext != "" && len(posIDs) > 0 {
			queries = append(queries, retrievalQuery{
				Item: rec, RecordID: rid, QueryID: rid + "#q", Text: qtext, PositiveIDs: posIDs,
			})
		}
	}
	return corpus, queries, nil
}

func (m *Module) patchHardNegatives(ctx context.Context, p domain.Principal, datasetID string, rec domain.Record, negs []record.Passage) error {
	patch := map[string]any{"hardNegatives": negs}
	if rec.Data["payload"] != nil {
		payload := asMap(rec.Data["payload"])
		payload["hardNegatives"] = negs
		patch["payload"] = payload
	}
	_, err := m.svc.PatchRecord(ctx, p, datasetID, ColDatasetItems, rec.ID, patch, rec.Version)
	return err
}

func queryTextFromData(v any) string {
	switch t := v.(type) {
	case record.Query:
		return t.Text
	case *record.Query:
		if t == nil {
			return ""
		}
		return t.Text
	case map[string]any:
		return asString(t["text"])
	default:
		return ""
	}
}

func queryTextFromPayload(v any) string {
	m := asMap(v)
	if m == nil {
		return ""
	}
	return queryTextFromData(m["query"])
}

func passagesFromData(v any) []record.Passage {
	switch t := v.(type) {
	case []record.Passage:
		return t
	case []any:
		out := make([]record.Passage, 0, len(t))
		for _, e := range t {
			out = append(out, passageFromAny(e))
		}
		return out
	default:
		return nil
	}
}

func passagesFromPayload(v any, field string) []record.Passage {
	m := asMap(v)
	if m == nil {
		return nil
	}
	return passagesFromData(m[field])
}

func passageFromAny(v any) record.Passage {
	switch t := v.(type) {
	case record.Passage:
		return t
	case map[string]any:
		return record.Passage{Text: asString(t["text"]), SourceID: asString(t["sourceId"])}
	default:
		return record.Passage{}
	}
}

func asMap(v any) map[string]any {
	switch t := v.(type) {
	case map[string]any:
		return t
	default:
		b, err := json.Marshal(v)
		if err != nil {
			return map[string]any{}
		}
		var m map[string]any
		if json.Unmarshal(b, &m) != nil {
			return map[string]any{}
		}
		return m
	}
}

func itoa(i int) string {
	return fmt.Sprintf("%d", i)
}
