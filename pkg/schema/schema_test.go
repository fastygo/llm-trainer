package schema_test

import (
	"testing"

	"github.com/fastygo/llm-trainer/pkg/schema"
)

func TestEntityModelParses(t *testing.T) {
	model, fp, err := schema.ParseAndValidate(schema.EntityModel())
	if err != nil {
		t.Fatal(err)
	}
	if fp == "" || model.Name != "fastygo-llm-trainer" {
		t.Fatalf("unexpected model: name=%s fp=%s", model.Name, fp)
	}
	want := []string{
		"datasets", "dataset_items", "dataset_versions", "review_batches", "eval_suites", "eval_cases",
		"experiments", "scores", "runs", "adapters", "sweeps", "models", "exports", "bundles",
	}
	for _, name := range want {
		if _, ok := model.CollectionByName(name); !ok {
			t.Errorf("missing collection %s", name)
		}
	}
	runs, ok := model.CollectionByName("runs")
	if !ok {
		t.Fatal("runs collection")
	}
	names := map[string]bool{}
	for _, f := range runs.Fields {
		names[f.Name] = true
	}
	for _, f := range []string{"leaseToken", "leaseUntil", "workerId", "datasetVersionId", "datasetVersionHash", "trainRecordIds", "evalSuiteId", "fromAdapterId", "outputAdapterId", "sweepId"} {
		if !names[f] {
			t.Errorf("runs missing field %s", f)
		}
	}
	models, ok := model.CollectionByName("models")
	if !ok {
		t.Fatal("models collection")
	}
	mnames := map[string]bool{}
	for _, f := range models.Fields {
		mnames[f.Name] = true
	}
	for _, f := range []string{"channel", "adapterPath", "promotedAt", "datasetVersion", "merged", "adapterId"} {
		if !mnames[f] {
			t.Errorf("models missing field %s", f)
		}
	}
}
