package trainer_test

import (
	"archive/zip"
	"context"
	"errors"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/reindex"
	"github.com/fastygo/server/pkg/domain"
)

func TestExportEmbeddingDefaultsToONNXAndRejectsGGUF(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ret-ds", "createDataset": true, "jsonl": retrievalLine,
	})); err != nil {
		t.Fatal(err)
	}
	modelID := succeedEmbeddingStub(t, svc, admin, "ret-ds", "exp-emb")
	out, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.exports.create", mustJSON(t, map[string]any{
		"modelId": modelID, "path": "artifacts/model.onnx",
	}))
	if err != nil {
		t.Fatal(err)
	}
	rec := out.(map[string]any)["record"].(domain.Record)
	if rec.Data["format"] != "onnx" {
		t.Fatalf("embedding export format: %v", rec.Data["format"])
	}
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.exports.create", mustJSON(t, map[string]any{
		"modelId": modelID, "format": "gguf_q8_0",
	})); err == nil {
		t.Fatal("GGUF must be rejected for embedding models")
	}
}

func TestReindexOwnerOnlyUsesMemoryAdapter(t *testing.T) {
	svc, mod, admin := setup(t)
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ret-ds", "createDataset": true, "jsonl": retrievalLine,
	})); err != nil {
		t.Fatal(err)
	}
	modelID := succeedEmbeddingStub(t, svc, admin, "ret-ds", "reidx")
	mem := &reindex.Memory{}
	mod.SetReindexAdapter(mem)

	agent := domain.DefaultAgentPrincipal("mcp-agent")
	if _, err := svc.ExecuteAction(ctx, agent, testServerDataset, "trainer.models.reindex", mustJSON(t, map[string]any{
		"modelId": modelID, "backend": "pgvector",
	})); err == nil {
		t.Fatal("agent must not reindex")
	} else if !errors.Is(err, domain.ErrForbidden) {
		t.Fatalf("want forbidden, got %v", err)
	}

	out, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.models.reindex", mustJSON(t, map[string]any{
		"modelId":    modelID,
		"backend":    "pgvector",
		"collection": "godudy_pages",
		"points":     []map[string]any{{"id": "p1", "vector": []float64{0.1, 0.2}}},
	}))
	if err != nil {
		t.Fatal(err)
	}
	res := out.(map[string]any)["result"].(reindex.Result)
	if res.Upserted != 1 || res.Collection != "godudy_pages" {
		t.Fatalf("reindex result: %+v", res)
	}
	if len(mem.Calls) != 1 {
		t.Fatalf("memory adapter calls: %d", len(mem.Calls))
	}
}

func TestEmbeddingBundleHasIndexingRecipe(t *testing.T) {
	svc, mod, admin := setup(t)
	ctx := context.Background()
	root := t.TempDir()
	mod.SetBundleRoot(root)
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ret-ds", "createDataset": true, "jsonl": retrievalLine,
	})); err != nil {
		t.Fatal(err)
	}
	modelID := succeedEmbeddingStub(t, svc, admin, "ret-ds", "bun-emb")
	out, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.bundles.create", mustJSON(t, map[string]any{
		"name": "emb-bundle", "modelId": modelID, "datasetIds": []string{"ret-ds"},
	}))
	if err != nil {
		t.Fatal(err)
	}
	path := asStringTest(out.(map[string]any)["record"].(domain.Record).Data["path"])
	zr, err := zip.OpenReader(path)
	if err != nil {
		t.Fatal(err)
	}
	defer zr.Close()
	names := map[string]bool{}
	for _, f := range zr.File {
		names[f.Name] = true
	}
	if !names["indexing_recipe.json"] {
		t.Fatalf("embedding bundle missing indexing_recipe.json: %v", names)
	}
}
