package embedder

import (
	"context"
	"os"
	"path/filepath"
	"testing"
)

func TestPythonEncodeReadsStdin(t *testing.T) {
	dir := t.TempDir()
	script := filepath.Join(dir, "fake-python")
	body := "#!/usr/bin/env python3\nimport json,sys\np=json.load(sys.stdin)\nprint(json.dumps({\"vectors\":{it[\"id\"]:[1.0,0.0] for it in p[\"items\"]}}))\n"
	if err := os.WriteFile(script, []byte(body), 0o755); err != nil {
		t.Fatal(err)
	}
	enc := Python{Bin: script}
	got, err := enc.Encode(context.Background(), "unused-model", []Item{{ID: "q1", Text: "hello", Role: "query"}})
	if err != nil {
		t.Fatal(err)
	}
	if len(got["q1"]) != 2 || got["q1"][0] != 1 {
		t.Fatalf("vectors: %+v", got)
	}
}
