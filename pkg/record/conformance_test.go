package record_test

import (
	"bufio"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/record"
)

const conformanceRoot = "testdata/conformance/v1"

// expectedSubstring maps invalid golden filenames (no .jsonl) to a required error fragment.
var expectedSubstring = map[string]string{
	"missing-contract":              "contract",
	"unknown-contract":              "unknown contract",
	"missing-consent":               "consent",
	"consent-no-training":           "llm_training",
	"missing-anonymization":         "anonymization",
	"anon-none":                     "none",
	"missing-review":                "review",
	"review-pending":                "approved",
	"frontier-claude":               "claude",
	"frontier-gpt":                  "gpt",
	"frontier-gemini":               "gemini",
	"frontier-grok":                 "grok",
	"unknown-generator":             "allow-list",
	"unknown-property":              "unknown property",
	"duplicate-key":                 "duplicate key",
	"dpo-missing-chosen":            "chosen",
	"dpo-frontier-chosen":           "claude",
	"dpo-frontier-rejected":         "gpt",
	"conversation-missing-consent":  "consent",
	"feedback-missing-consent":      "consent",
	"retrieval-missing-query":       "query",
	"retrieval-missing-positives":   "positives",
	"retrieval-frontier-query":      "claude",
	"retrieval-missing-consent":     "consent",
}

func TestConformanceValid(t *testing.T) {
	dir := filepath.Join(repoRoot(t), conformanceRoot, "valid")
	files, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(files) < 5 {
		t.Fatalf("want golden files for conversation, feedback, sft, dpo, retrieval, got %d", len(files))
	}
	for _, f := range files {
		if f.IsDir() || !strings.HasSuffix(f.Name(), ".jsonl") {
			continue
		}
		path := filepath.Join(dir, f.Name())
		lines := readJSONL(t, path)
		if len(lines) == 0 {
			t.Errorf("%s: empty", f.Name())
			continue
		}
		for i, line := range lines {
			if _, err := record.ValidateJSON(line); err != nil {
				t.Errorf("%s:%d: valid golden rejected: %v", f.Name(), i+1, err)
			}
		}
	}
}

func TestConformanceInvalid(t *testing.T) {
	dir := filepath.Join(repoRoot(t), conformanceRoot, "invalid")
	files, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	seen := map[string]bool{}
	for _, f := range files {
		if f.IsDir() || !strings.HasSuffix(f.Name(), ".jsonl") {
			continue
		}
		name := strings.TrimSuffix(f.Name(), ".jsonl")
		want, ok := expectedSubstring[name]
		if !ok {
			t.Errorf("%s: add expectedSubstring for this golden", f.Name())
			continue
		}
		seen[name] = true
		path := filepath.Join(dir, f.Name())
		lines := readJSONL(t, path)
		if len(lines) == 0 {
			t.Errorf("%s: empty", f.Name())
			continue
		}
		for i, line := range lines {
			_, err := record.ValidateJSON(line)
			if err == nil {
				t.Errorf("%s:%d: expected rejection", f.Name(), i+1)
				continue
			}
			if !strings.Contains(strings.ToLower(err.Error()), strings.ToLower(want)) {
				t.Errorf("%s:%d: want %q in %v", f.Name(), i+1, want, err)
			}
		}
	}
	for name := range expectedSubstring {
		if !seen[name] {
			t.Errorf("missing invalid golden %s.jsonl", name)
		}
	}
	required := []string{
		"missing-contract", "unknown-contract",
		"missing-consent", "consent-no-training",
		"missing-anonymization", "anon-none",
		"missing-review", "review-pending",
		"frontier-claude", "frontier-gpt", "frontier-gemini", "frontier-grok",
		"unknown-generator", "unknown-property", "duplicate-key",
		"dpo-missing-chosen", "dpo-frontier-chosen", "dpo-frontier-rejected",
		"retrieval-missing-query", "retrieval-missing-positives", "retrieval-frontier-query",
	}
	for _, name := range required {
		if !seen[name] {
			t.Errorf("conformance suite missing required invalid case %s", name)
		}
	}
}

func readJSONL(t *testing.T, path string) [][]byte {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	var lines [][]byte
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64*1024), 4<<20)
	for sc.Scan() {
		b := append([]byte(nil), sc.Bytes()...)
		if len(strings.TrimSpace(string(b))) == 0 {
			continue
		}
		lines = append(lines, b)
	}
	if err := sc.Err(); err != nil {
		t.Fatal(err)
	}
	return lines
}

func repoRoot(t *testing.T) string {
	t.Helper()
	dir, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 8; i++ {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir
		}
		dir = filepath.Dir(dir)
	}
	t.Fatal("go.mod not found")
	return ""
}
