package reindex_test

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/reindex"
)

func TestMemoryNeverDials(t *testing.T) {
	mem := &reindex.Memory{}
	res, err := mem.Reindex(context.Background(), reindex.Spec{
		Backend: "pgvector", Collection: "godudy", Points: []reindex.Point{{ID: "1", Vector: []float64{1, 0}}},
	})
	if err != nil || res.Upserted != 1 {
		t.Fatalf("%+v %v", res, err)
	}
}

func TestLookupEmptyURLIsMemory(t *testing.T) {
	a := reindex.Lookup("pgvector", "")
	if a.Name() != "memory" {
		t.Fatalf("CI must not open pgvector, got %s", a.Name())
	}
}

func TestPgvectorFakeServer(t *testing.T) {
	var got reindex.Spec
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/reindex" || r.Method != http.MethodPut {
			http.NotFound(w, r)
			return
		}
		body, _ := io.ReadAll(r.Body)
		if err := json.Unmarshal(body, &got); err != nil {
			t.Error(err)
		}
		_ = json.NewEncoder(w).Encode(reindex.Result{Backend: "pgvector", Collection: got.Collection, Upserted: len(got.Points)})
	}))
	defer srv.Close()
	ad := &reindex.HTTPAdapter{NameValue: "pgvector", Client: srv.Client()}
	res, err := ad.Reindex(context.Background(), reindex.Spec{
		Backend: "pgvector", BaseURL: srv.URL, Collection: "pages",
		Points: []reindex.Point{{ID: "p1", Vector: []float64{0.1, 0.2}}},
		Recipe: reindex.IndexingRecipe{Dimension: 2, Normalize: true, Pooling: "mean", ArtifactSHA256: "abc", Quant: "gguf_q8_0"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.Upserted != 1 || got.Collection != "pages" || !got.Recipe.Normalize {
		t.Fatalf("pgvector fake: %+v got=%+v", res, got)
	}
}

func TestQdrantFakeServer(t *testing.T) {
	var path string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		path = r.URL.Path
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"status":"ok","result":{"upserted":2}}`))
	}))
	defer srv.Close()
	ad := &reindex.HTTPAdapter{NameValue: "qdrant", Client: srv.Client()}
	res, err := ad.Reindex(context.Background(), reindex.Spec{
		Backend: "qdrant", BaseURL: srv.URL, Collection: "godudy",
		Points: []reindex.Point{{ID: "a"}, {ID: "b"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if path != "/collections/godudy/points" {
		t.Fatalf("qdrant path %s", path)
	}
	if res.Upserted != 2 {
		t.Fatalf("upserted %d", res.Upserted)
	}
}

func TestHTTPAdapterRefusesEmptyURL(t *testing.T) {
	ad := &reindex.HTTPAdapter{NameValue: "pgvector"}
	if _, err := ad.Reindex(context.Background(), reindex.Spec{Backend: "pgvector"}); err == nil {
		t.Fatal("must not dial a default production host")
	}
}

func TestMemoryRefusesMixedArtifacts(t *testing.T) {
	mem := &reindex.Memory{}
	r1 := reindex.IndexingRecipe{ArtifactSHA256: "aaa", Quant: "gguf_q8_0"}
	r2 := reindex.IndexingRecipe{ArtifactSHA256: "bbb", Quant: "gguf_q8_0"}
	if _, err := mem.Reindex(context.Background(), reindex.Spec{
		Collection: "godudy", Recipe: r1, Points: []reindex.Point{{ID: "1"}},
	}); err != nil {
		t.Fatal(err)
	}
	_, err := mem.Reindex(context.Background(), reindex.Spec{
		Collection: "godudy", Recipe: r2, Points: []reindex.Point{{ID: "2"}},
	})
	if err == nil {
		t.Fatal("mixed artifact hashes must be refused")
	}
	if err := reindex.CheckArtifactMatch(r1, r2); err == nil {
		t.Fatal("CheckArtifactMatch must refuse different hashes")
	}
}
