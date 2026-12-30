package trainer_test

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/trainer"
)

func testdataFile(t *testing.T, name string) string {
	t.Helper()
	p := filepath.Join("..", "..", "testdata", name)
	b, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func TestImportSampleAndForbiddenFiles(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()

	out, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId":     "godudy-ds-v0",
		"createDataset": true,
		"jsonl":         testdataFile(t, "sample.jsonl"),
	}))
	if err != nil {
		t.Fatal(err)
	}
	rep := out.(trainer.ImportReport)
	if rep.Accepted != 4 || rep.Rejected != 0 {
		t.Fatalf("sample.jsonl: %+v", rep)
	}

	out, err = svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "godudy-ds-v0",
		"jsonl":     testdataFile(t, "forbidden.jsonl"),
	}))
	if err != nil {
		t.Fatal(err)
	}
	rep = out.(trainer.ImportReport)
	if rep.Accepted != 0 || rep.Rejected != 4 {
		t.Fatalf("forbidden.jsonl must reject all four frontier rows: %+v", rep)
	}
}
