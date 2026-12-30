package trainer_test

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/record"
	"github.com/fastygo/llm-trainer/pkg/trainer"
	"github.com/fastygo/server/pkg/domain"
)

func TestValidateActionDoesNotImport(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	root := "."
	for i := 0; i < 6; i++ {
		if _, err := os.Stat(filepath.Join(root, "testdata", "sample.jsonl")); err == nil {
			break
		}
		root = filepath.Join(root, "..")
	}
	raw, err := os.ReadFile(filepath.Join(root, "testdata", "sample.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	out, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.validate", mustJSON(t, map[string]any{
		"jsonl": string(raw),
		"file":  "testdata/sample.jsonl",
	}))
	if err != nil {
		t.Fatal(err)
	}
	rep, ok := out.(record.Report)
	if !ok {
		t.Fatalf("want record.Report, got %T", out)
	}
	if !rep.Valid || rep.Accepted != 4 {
		t.Fatalf("validate sample: %+v", rep)
	}
	page, err := svc.QueryRecords(ctx, admin, testServerDataset, trainer.ColDatasetItems, domain.Query{Limit: 10})
	if err != nil {
		t.Fatal(err)
	}
	if len(page.Records) != 0 {
		t.Fatalf("validate must not import, got %d items", len(page.Records))
	}

	bad, err := os.ReadFile(filepath.Join(root, "testdata", "forbidden.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	out, err = svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.validate", mustJSON(t, map[string]any{
		"jsonl": string(bad),
	}))
	if err != nil {
		t.Fatal(err)
	}
	rep = out.(record.Report)
	if rep.Valid || rep.Rejected != 4 {
		t.Fatalf("validate forbidden: %+v", rep)
	}
}
