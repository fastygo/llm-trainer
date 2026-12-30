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
		"datasets", "dataset_items", "eval_suites", "eval_cases",
		"experiments", "scores", "runs", "models", "exports", "bundles",
	}
	for _, name := range want {
		if _, ok := model.CollectionByName(name); !ok {
			t.Errorf("missing collection %s", name)
		}
	}
}
