package record_test

import (
	"testing"

	"github.com/fastygo/llm-trainer/pkg/record"
)

func TestParseAndValidateAllowedAndFrontier(t *testing.T) {
	good := `{"id":"1","schema_version":"1.0","type":"sft","messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"A","generator":"Qwen/Qwen3-1.7B"}],"provenance":{"turns":[{"message_index":1,"target":"messages","model":"Qwen/Qwen3-1.7B","provider":"cloud_ru","license":"Apache-2.0","training_allowed":true}]},"consent":{"purposes":["llm_training"]},"anonymization":{"status":"not_applicable"},"review":{"status":"approved"}}`
	rec, err := record.ParseLine([]byte(good))
	if err != nil {
		t.Fatal(err)
	}
	if err := record.Validate(rec); err != nil {
		t.Fatalf("allowed record rejected: %v", err)
	}

	bad := `{"id":"2","schema_version":"1.0","type":"sft","messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"A","generator":"claude-3.5"}],"provenance":{"turns":[{"message_index":1,"target":"messages","model":"claude-3.5-sonnet","provider":"anthropic","license":"proprietary","training_allowed":true}]}}`
	rec, err = record.ParseLine([]byte(bad))
	if err != nil {
		t.Fatal(err)
	}
	if err := record.Validate(rec); err == nil {
		t.Fatal("frontier record must be rejected")
	}
}

func TestDPORequiresChosenRejected(t *testing.T) {
	line := `{"id":"3","schema_version":"1.0","type":"dpo","messages":[{"role":"user","content":"Q"}],"provenance":{"turns":[{"model":"human_edit","provider":"local","training_allowed":true}]}}`
	rec, err := record.ParseLine([]byte(line))
	if err != nil {
		t.Fatal(err)
	}
	if err := record.Validate(rec); err == nil {
		t.Fatal("dpo without chosen/rejected must fail")
	}
}

func TestInvalidJSON(t *testing.T) {
	if _, err := record.ParseLine([]byte("{not json")); err == nil {
		t.Fatal("expected JSON error")
	}
}
