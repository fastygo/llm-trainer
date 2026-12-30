package trainer_test

import (
	"bytes"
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
		"datasetId":     "godudy-ret-v0",
		"createDataset": true,
		"jsonl":         testdataFile(t, "retrieval.jsonl"),
	}))
	if err != nil {
		t.Fatal(err)
	}
	rep = out.(trainer.ImportReport)
	if rep.Accepted != 9 || rep.Rejected != 0 {
		t.Fatalf("retrieval.jsonl: %+v", rep)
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

func TestLocaleFilesExist(t *testing.T) {
	for _, rel := range []string{"web/locales/en.json", "web/locales/ru.json"} {
		p := filepath.Join("..", "..", rel)
		if _, err := os.Stat(p); err != nil {
			t.Errorf("UI locale file missing: %s", rel)
		}
	}
}

func TestWebDoesNotAssignInnerHTML(t *testing.T) {
	for _, rel := range []string{"web/console.html", "web/overlay.js"} {
		p := filepath.Join("..", "..", rel)
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		if bytes.Contains(b, []byte("innerHTML")) {
			t.Errorf("%s must not use innerHTML; render record data with textContent and DOM APIs", rel)
		}
	}
}
