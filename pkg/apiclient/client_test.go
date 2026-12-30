package apiclient_test

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/apiclient"
)

func TestClientPostsActionWithBearer(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/v1/datasets/trainer/actions/trainer.preview" {
			http.NotFound(w, r)
			return
		}
		if r.Header.Get("Authorization") != "Bearer owner-token" {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		body, _ := io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{"ok": true, "echo": json.RawMessage(body)})
	}))
	defer srv.Close()

	c := &apiclient.Client{BaseURL: srv.URL, Dataset: "trainer", Token: "owner-token", HTTPClient: srv.Client()}
	raw, err := c.Action("trainer.preview", map[string]any{})
	if err != nil {
		t.Fatal(err)
	}
	if !json.Valid(raw) {
		t.Fatalf("invalid json: %s", raw)
	}
}
