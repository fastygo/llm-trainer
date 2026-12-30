package retrieval_test

import (
	"testing"

	"github.com/fastygo/llm-trainer/pkg/retrieval"
)

func TestBM25RanksLexicalMatchAndSkipsPositives(t *testing.T) {
	idx := retrieval.NewBM25([]retrieval.Passage{
		{ID: "pos", Text: "YSELF is a personal page not a social network"},
		{ID: "hard", Text: "YSELF personal page about identity"},
		{ID: "easy", Text: "weather forecast tomorrow rain"},
	})
	hits := idx.Search("YSELF personal page", 5, map[string]bool{"pos": true})
	if len(hits) == 0 {
		t.Fatal("expected hard negative candidate")
	}
	if hits[0].ID != "hard" {
		t.Fatalf("want hard first, got %+v", hits)
	}
	for _, h := range hits {
		if h.ID == "pos" {
			t.Fatal("positive must be excluded")
		}
	}
}

func TestCosineAndMetrics(t *testing.T) {
	if retrieval.Cosine([]float64{1, 0}, []float64{1, 0}) < 0.99 {
		t.Fatal("identical vectors")
	}
	passages := []retrieval.Passage{{ID: "p1", Text: "a"}, {ID: "p2", Text: "b"}, {ID: "p3", Text: "c"}}
	q := []float64{1, 0}
	vecs := map[string][]float64{"p1": {1, 0}, "p2": {0.2, 0.8}, "p3": {0, 1}}
	hits := retrieval.RankBruteForce(q, passages, vecs, 10)
	if hits[0].ID != "p1" {
		t.Fatalf("p1 should rank first: %+v", hits)
	}
	m := retrieval.Evaluate([]retrieval.QueryEval{{
		Relevant: []string{"p1"},
		Hits:     hits,
	}}, 10)
	if m.RecallAtK != 1 || m.MRR10 != 1 || m.NDCG10 != 1 {
		t.Fatalf("perfect ranking: %+v", m)
	}
	base := retrieval.Evaluate([]retrieval.QueryEval{{
		Relevant: []string{"p1"},
		Hits:     []retrieval.Hit{{ID: "p3"}, {ID: "p2"}, {ID: "p1"}},
	}}, 10)
	if !retrieval.Beats(m, base, 0.01) {
		t.Fatalf("candidate should beat base: cand=%+v base=%+v", m, base)
	}
	if retrieval.Beats(base, m, 0.01) {
		t.Fatal("worse model must not beat better")
	}
}
