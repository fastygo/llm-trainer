package langfuse_test

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/langfuse"
)

func TestLangfuseFakePublicAPI(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		user, pass, ok := r.BasicAuth()
		if !ok || user != "pk" || pass != "sk" {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		switch {
		case r.URL.Path == "/api/public/v2/datasets":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"data": []map[string]any{{"id": "ds-1", "name": "godudy-eval", "description": "holdout"}},
			})
		case r.URL.Path == "/api/public/dataset-items":
			if r.URL.Query().Get("datasetName") != "godudy-eval" {
				w.WriteHeader(http.StatusBadRequest)
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]any{
				"data": []map[string]any{{
					"id": "item-1", "datasetName": "godudy-eval",
					"input":          map[string]any{"text": "What is YSELF?"},
					"expectedOutput": "A personal page.",
				}},
			})
		case r.URL.Path == "/api/public/v2/scores":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"data": []map[string]any{{"id": "sc-1", "name": "clarity", "value": 0.9, "traceId": "t1"}},
			})
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	c := &langfuse.Client{BaseURL: srv.URL, PublicKey: "pk", SecretKey: "sk", HTTPClient: srv.Client()}
	ds, err := c.ListDatasets(context.Background())
	if err != nil || len(ds) != 1 || ds[0].Name != "godudy-eval" {
		t.Fatalf("datasets: %+v %v", ds, err)
	}
	items, err := c.ListDatasetItems(context.Background(), "godudy-eval")
	if err != nil || len(items) != 1 {
		t.Fatalf("items: %+v %v", items, err)
	}
	scores, err := c.ListScores(context.Background())
	if err != nil || len(scores) != 1 || scores[0].Value != 0.9 {
		t.Fatalf("scores: %+v %v", scores, err)
	}
}
