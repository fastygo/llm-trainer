package record_test

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/record"
)

func TestValidateJSONLSampleAndForbidden(t *testing.T) {
	root := repoRoot(t)
	f, err := os.Open(filepath.Join(root, "testdata", "sample.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	ok := record.ValidateJSONL(f, "testdata/sample.jsonl")
	if !ok.Valid || ok.Accepted != 4 || ok.Rejected != 0 {
		t.Fatalf("sample: %+v", ok)
	}
	if !strings.Contains(ok.FormatHuman(), "4 accepted") {
		t.Fatalf("human summary: %s", ok.FormatHuman())
	}

	bad, err := os.Open(filepath.Join(root, "testdata", "forbidden.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	defer bad.Close()
	rep := record.ValidateJSONL(bad, "testdata/forbidden.jsonl")
	if rep.Valid || rep.Rejected != 4 {
		t.Fatalf("forbidden: %+v", rep)
	}
	human := rep.FormatHuman()
	if !strings.Contains(human, "testdata/forbidden.jsonl:1:") {
		t.Fatalf("want line-numbered error, got %s", human)
	}
}

func TestValidateJSONLEmptyIsValid(t *testing.T) {
	rep := record.ValidateJSONL(strings.NewReader("\n\n"), "empty.jsonl")
	if !rep.Valid || rep.Accepted != 0 {
		t.Fatalf("%+v", rep)
	}
}
