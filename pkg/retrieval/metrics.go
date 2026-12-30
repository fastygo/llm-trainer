package retrieval

import (
	"math"
	"sort"
)

// Cosine is cosine similarity. Zero vectors score 0.
func Cosine(a, b []float64) float64 {
	if len(a) == 0 || len(b) == 0 {
		return 0
	}
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	var dot, na, nb float64
	for i := 0; i < n; i++ {
		dot += a[i] * b[i]
		na += a[i] * a[i]
		nb += b[i] * b[i]
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

// QueryEval is one query's ranked hits against relevant passage IDs.
type QueryEval struct {
	Relevant []string
	Hits     []Hit
}

// Metrics is micro-averaged retrieval quality.
type Metrics struct {
	RecallAtK float64 `json:"recallAtK"`
	MRR10     float64 `json:"mrrAt10"`
	NDCG10    float64 `json:"ndcgAt10"`
	K         int     `json:"k"`
	Queries   int     `json:"queries"`
}

// RankBruteForce scores every passage against the query vector (eval-only, in-memory).
func RankBruteForce(query []float64, passages []Passage, vectors map[string][]float64, k int) []Hit {
	if k <= 0 {
		k = 10
	}
	hits := make([]Hit, 0, len(passages))
	for _, p := range passages {
		v, ok := vectors[p.ID]
		if !ok {
			continue
		}
		hits = append(hits, Hit{ID: p.ID, Score: Cosine(query, v)})
	}
	sort.Slice(hits, func(i, j int) bool {
		if hits[i].Score == hits[j].Score {
			return hits[i].ID < hits[j].ID
		}
		return hits[i].Score > hits[j].Score
	})
	if len(hits) > k {
		hits = hits[:k]
	}
	return hits
}

// Evaluate averages recall@k, MRR@10, and nDCG@10 over queries.
func Evaluate(queries []QueryEval, k int) Metrics {
	if k <= 0 {
		k = 10
	}
	if len(queries) == 0 {
		return Metrics{K: k}
	}
	var rec, mrr, ndcg float64
	for _, q := range queries {
		rel := map[string]bool{}
		for _, id := range q.Relevant {
			rel[id] = true
		}
		if len(rel) == 0 {
			continue
		}
		rec += recallAtK(q.Hits, rel, k)
		mrr += mrrAt(q.Hits, rel, 10)
		ndcg += ndcgAt(q.Hits, rel, 10)
	}
	n := float64(len(queries))
	return Metrics{RecallAtK: rec / n, MRR10: mrr / n, NDCG10: ndcg / n, K: k, Queries: len(queries)}
}

func recallAtK(hits []Hit, rel map[string]bool, k int) float64 {
	var hit int
	for i, h := range hits {
		if i >= k {
			break
		}
		if rel[h.ID] {
			hit++
		}
	}
	return float64(hit) / float64(len(rel))
}

func mrrAt(hits []Hit, rel map[string]bool, k int) float64 {
	for i, h := range hits {
		if i >= k {
			break
		}
		if rel[h.ID] {
			return 1 / float64(i+1)
		}
	}
	return 0
}

func ndcgAt(hits []Hit, rel map[string]bool, k int) float64 {
	var dcg float64
	for i, h := range hits {
		if i >= k {
			break
		}
		if rel[h.ID] {
			dcg += 1 / math.Log2(float64(i+2))
		}
	}
	ideal := len(rel)
	if ideal > k {
		ideal = k
	}
	var idcg float64
	for i := 0; i < ideal; i++ {
		idcg += 1 / math.Log2(float64(i+2))
	}
	if idcg == 0 {
		return 0
	}
	return dcg / idcg
}

// Beats reports whether candidate improves on base by at least delta on MRR@10
// and does not regress recall@k or nDCG@10.
func Beats(candidate, base Metrics, delta float64) bool {
	if delta < 0 {
		delta = 0
	}
	return candidate.MRR10 >= base.MRR10+delta &&
		candidate.RecallAtK+1e-9 >= base.RecallAtK &&
		candidate.NDCG10+1e-9 >= base.NDCG10
}
