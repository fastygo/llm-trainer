// Package embedder encodes text for retrieval eval. The trainer owns encoding
// for promotable evals; callers never supply those vectors.
package embedder

import "context"

// Item is one query or passage to encode.
type Item struct {
	ID   string `json:"id"`
	Text string `json:"text"`
	Role string `json:"role,omitempty"`
}

// Encoder maps texts to dense vectors for a checkpoint or adapter path.
type Encoder interface {
	Encode(ctx context.Context, modelPath string, items []Item) (map[string][]float64, error)
}
