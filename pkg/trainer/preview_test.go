package trainer_test

import (
	"context"
	"testing"

	"github.com/fastygo/server/pkg/domain"
)

func TestPreviewListsPendingRuns(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ds1", "createDataset": true, "jsonl": fourTypes,
	})); err != nil {
		t.Fatal(err)
	}
	created, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.create", mustJSON(t, map[string]any{
		"type": "sft", "datasetId": "ds1", "recipe": map[string]any{"preset": "smoke", "stub": true},
	}))
	if err != nil {
		t.Fatal(err)
	}
	id := created.(map[string]any)["record"].(domain.Record).ID
	out, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.preview", mustJSON(t, map[string]any{}))
	if err != nil {
		t.Fatal(err)
	}
	wrap := out.(map[string]any)
	if wrap["kind"] != "trainer-preview" {
		t.Fatalf("kind: %v", wrap["kind"])
	}
	runs, _ := wrap["runs"].([]map[string]any)
	if len(runs) != 1 {
		t.Fatalf("pending runs: %d (%T)", len(runs), wrap["runs"])
	}
	if runs[0]["id"] != id {
		t.Fatalf("run id: %v", runs[0]["id"])
	}
}
