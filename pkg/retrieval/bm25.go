// Package retrieval is in-memory BM25 mining and cosine ranking.
// The trainer stays autonomous: no vector database is required.
package retrieval

import (
	"math"
	"sort"
	"strings"
	"unicode"
)

// Passage is a corpus document for mining or eval.
type Passage struct {
	ID   string
	Text string
}

// Hit is a ranked passage.
type Hit struct {
	ID    string
	Score float64
}

// BM25Index is a tiny in-memory BM25 index (k1=1.2, b=0.75).
type BM25Index struct {
	passages []Passage
	df       map[string]int
	tf       []map[string]int
	dl       []int
	avgdl    float64
	n        int
}

// NewBM25 builds an index over passages. Duplicate IDs keep the first text.
func NewBM25(passages []Passage) *BM25Index {
	seen := map[string]bool{}
	var uniq []Passage
	for _, p := range passages {
		if p.ID == "" || strings.TrimSpace(p.Text) == "" || seen[p.ID] {
			continue
		}
		seen[p.ID] = true
		uniq = append(uniq, p)
	}
	idx := &BM25Index{
		passages: uniq,
		df:       map[string]int{},
		tf:       make([]map[string]int, len(uniq)),
		dl:       make([]int, len(uniq)),
		n:        len(uniq),
	}
	var total int
	for i, p := range uniq {
		toks := tokenize(p.Text)
		tf := map[string]int{}
		for _, t := range toks {
			tf[t]++
		}
		idx.tf[i] = tf
		idx.dl[i] = len(toks)
		total += len(toks)
		for t := range tf {
			idx.df[t]++
		}
	}
	if len(uniq) > 0 {
		idx.avgdl = float64(total) / float64(len(uniq))
	}
	return idx
}

func (idx *BM25Index) idf(term string) float64 {
	df := idx.df[term]
	return math.Log(1 + (float64(idx.n-df)+0.5)/(float64(df)+0.5))
}

// Search ranks passages for query, skipping IDs in exclude.
func (idx *BM25Index) Search(query string, k int, exclude map[string]bool) []Hit {
	if k <= 0 {
		k = 4
	}
	qtf := map[string]int{}
	for _, t := range tokenize(query) {
		qtf[t]++
	}
	const k1, b = 1.2, 0.75
	hits := make([]Hit, 0, len(idx.passages))
	for i, p := range idx.passages {
		if exclude[p.ID] {
			continue
		}
		var score float64
		dl := float64(idx.dl[i])
		for t, qf := range qtf {
			tf := float64(idx.tf[i][t])
			if tf == 0 {
				continue
			}
			idf := idx.idf(t)
			den := tf + k1*(1-b+b*dl/(idx.avgdl+1e-9))
			score += float64(qf) * idf * (tf * (k1 + 1)) / den
		}
		if score > 0 {
			hits = append(hits, Hit{ID: p.ID, Score: score})
		}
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

func tokenize(s string) []string {
	s = strings.ToLower(s)
	var b strings.Builder
	var out []string
	flush := func() {
		if b.Len() == 0 {
			return
		}
		out = append(out, b.String())
		b.Reset()
	}
	for _, r := range s {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			b.WriteRune(r)
			continue
		}
		flush()
	}
	flush()
	return out
}
