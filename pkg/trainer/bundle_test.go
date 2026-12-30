package trainer_test

import (
	"archive/zip"
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/fastygo/server/pkg/domain"
)

func TestBundlePacksZip(t *testing.T) {
	svc, mod, admin := setup(t)
	ctx := context.Background()
	root := t.TempDir()
	mod.SetBundleRoot(root)

	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ds1", "createDataset": true, "jsonl": fourTypes,
	})); err != nil {
		t.Fatal(err)
	}
	gguf := filepath.Join(root, "model.gguf")
	if err := os.WriteFile(gguf, []byte("GGUF\x00stub"), 0o644); err != nil {
		t.Fatal(err)
	}
	created, _ := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.create", mustJSON(t, map[string]any{
		"type": "sft", "datasetId": "ds1", "recipe": map[string]any{"preset": "smoke", "stub": true},
	}))
	runID := created.(map[string]any)["record"].(domain.Record).ID
	svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.approve", mustJSON(t, map[string]any{"runId": runID}))
	rec, token := claimWithLease(t, svc, admin, "w1")
	reported, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.report", mustJSON(t, map[string]any{
		"runId": rec.ID, "status": "succeeded", "workerId": "w1", "leaseToken": token, "artifactPath": gguf,
	}))
	if err != nil {
		t.Fatal(err)
	}
	modelID := reported.(map[string]any)["record"].(domain.Record).Data["outputModelId"].(string)
	seedArenaCases(t, svc, admin, "bundle-suite")
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.eval.arena", mustJSON(t, map[string]any{
		"suiteId": "bundle-suite", "modelId": modelID,
	})); err != nil {
		t.Fatal(err)
	}

	out, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.bundles.create", mustJSON(t, map[string]any{
		"name":        "godudy-v0",
		"modelId":     modelID,
		"datasetIds":  []string{"ds1"},
		"evalSuiteId": "bundle-suite",
	}))
	if err != nil {
		t.Fatal(err)
	}
	wrap := out.(map[string]any)
	brec := wrap["record"].(domain.Record)
	if brec.Data["status"] != "succeeded" {
		t.Fatalf("bundle status: %v wrap=%v", brec.Data["status"], wrap)
	}
	path := asStringTest(brec.Data["path"])
	if path == "" {
		t.Fatal("bundle path missing")
	}
	zr, err := zip.OpenReader(path)
	if err != nil {
		t.Fatal(err)
	}
	defer zr.Close()
	names := map[string]bool{}
	for _, f := range zr.File {
		names[f.Name] = true
	}
	for _, want := range []string{"MANIFEST.json", "recipe.json", "indexing_recipe.json", "harness.json", "datasets/ds1.jsonl", "eval/suite.json", "eval/cases.jsonl", "weights/model.gguf"} {
		if !names[want] {
			t.Errorf("zip missing %s (have %v)", want, names)
		}
	}
}

func TestBundleFailsWhenWeightsMissing(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ds1", "createDataset": true, "jsonl": fourTypes,
	})); err != nil {
		t.Fatal(err)
	}
	modelID := succeedStubModel(t, svc, admin, "ds1", "no-weights")
	_, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.bundles.create", mustJSON(t, map[string]any{
		"name": "incomplete", "modelId": modelID,
	}))
	if err == nil {
		t.Fatal("bundle without weights on disk must fail")
	}
}

func asStringTest(v any) string {
	if v == nil {
		return ""
	}
	s, _ := v.(string)
	return s
}
