// Package reindex talks to serving-side vector stores.
// The trainer stays autonomous: reindex is an owner-approved publish step
// and is never required to train or evaluate. Tests use fake HTTP servers.
package reindex

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"
)

// IndexingRecipe tells the serving side how to embed and chunk.
type IndexingRecipe struct {
	ModelID       string `json:"modelId"`
	ModelVersion  string `json:"modelVersion"`
	Dimension     int    `json:"dimension"`
	Normalize     bool   `json:"normalize"`
	Pooling       string `json:"pooling"`
	ChunkSize     int    `json:"chunkSize"`
	ChunkOverlap  int    `json:"chunkOverlap"`
	QueryPrefix   string `json:"queryPrefix"`
	PassagePrefix string `json:"passagePrefix"`
	VectorBackend string `json:"vectorBackend,omitempty"`
}

// Point is one vector to upsert.
type Point struct {
	ID     string    `json:"id"`
	Vector []float64 `json:"vector"`
	Text   string    `json:"text,omitempty"`
}

// Spec is a reindex request.
type Spec struct {
	Backend    string         `json:"backend"`
	BaseURL    string         `json:"baseUrl"`
	Collection string         `json:"collection"`
	Dimension  int            `json:"dimension"`
	Recipe     IndexingRecipe `json:"recipe"`
	Points     []Point        `json:"points"`
}

// Result is what the adapter reports (no live query of production data).
type Result struct {
	Backend    string `json:"backend"`
	Collection string `json:"collection"`
	Upserted   int    `json:"upserted"`
}

// Adapter upserts vectors into a serving store. Fake implementations never
// open a production database connection.
type Adapter interface {
	Name() string
	Reindex(ctx context.Context, spec Spec) (Result, error)
}

// Memory is an in-process adapter used when no BaseURL is configured (CI).
type Memory struct {
	mu    sync.Mutex
	Calls []Spec
	Last  map[string][]Point
	Fail  error
}

func (m *Memory) Name() string { return "memory" }

func (m *Memory) Reindex(_ context.Context, spec Spec) (Result, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.Calls = append(m.Calls, spec)
	if m.Fail != nil {
		return Result{}, m.Fail
	}
	if m.Last == nil {
		m.Last = map[string][]Point{}
	}
	m.Last[spec.Collection] = spec.Points
	return Result{Backend: "memory", Collection: spec.Collection, Upserted: len(spec.Points)}, nil
}

// HTTPAdapter posts JSON to a sidecar (pgvector) or Qdrant REST.
type HTTPAdapter struct {
	NameValue string
	Client    *http.Client
}

func (a *HTTPAdapter) Name() string {
	if a.NameValue == "" {
		return "http"
	}
	return a.NameValue
}

func (a *HTTPAdapter) client() *http.Client {
	if a.Client != nil {
		return a.Client
	}
	return &http.Client{Timeout: 10 * time.Second}
}

func (a *HTTPAdapter) Reindex(ctx context.Context, spec Spec) (Result, error) {
	if strings.TrimSpace(spec.BaseURL) == "" {
		return Result{}, fmt.Errorf("baseUrl is required for %s (refusing implicit production DB)", a.Name())
	}
	body, err := json.Marshal(spec)
	if err != nil {
		return Result{}, err
	}
	url := strings.TrimRight(spec.BaseURL, "/")
	switch strings.ToLower(spec.Backend) {
	case "qdrant":
		url += "/collections/" + spec.Collection + "/points"
	default:
		url += "/reindex"
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPut, url, bytes.NewReader(body))
	if err != nil {
		return Result{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := a.client().Do(req)
	if err != nil {
		return Result{}, err
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return Result{}, fmt.Errorf("%s reindex: HTTP %d %s", a.Name(), resp.StatusCode, string(raw))
	}
	var out Result
	if len(raw) > 0 {
		_ = json.Unmarshal(raw, &out)
	}
	if out.Upserted == 0 {
		out.Upserted = len(spec.Points)
	}
	out.Backend = a.Name()
	out.Collection = spec.Collection
	return out, nil
}

// Lookup returns a CI-safe adapter. Empty baseURL uses Memory.
func Lookup(backend, baseURL string) Adapter {
	b := strings.ToLower(strings.TrimSpace(backend))
	if strings.TrimSpace(baseURL) == "" {
		return &Memory{}
	}
	switch b {
	case "qdrant":
		return &HTTPAdapter{NameValue: "qdrant"}
	default:
		return &HTTPAdapter{NameValue: "pgvector"}
	}
}
