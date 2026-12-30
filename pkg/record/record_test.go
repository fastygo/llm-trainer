package record_test

import (
	"testing"

	"github.com/fastygo/llm-trainer/pkg/record"
)

func TestParseAndValidateAllowedAndFrontier(t *testing.T) {
	good := `{"id":"1","contract":"llm-trainer/v1","type":"sft","messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"A","generator":"Qwen/Qwen3-1.7B"}],"provenance":{"turns":[{"message_index":1,"target":"messages","model":"Qwen/Qwen3-1.7B","provider":"cloud_ru","license":"Apache-2.0","training_allowed":true}]},"consent":{"purposes":["llm_training"]},"anonymization":{"status":"not_applicable"},"review":{"status":"approved"}}`
	rec, err := record.ParseLine([]byte(good))
	if err != nil {
		t.Fatal(err)
	}
	if err := record.Validate(rec); err != nil {
		t.Fatalf("allowed record rejected: %v", err)
	}

	bad := `{"id":"2","contract":"llm-trainer/v1","type":"sft","messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"A","generator":"claude-3.5"}],"provenance":{"turns":[{"message_index":1,"target":"messages","model":"claude-3.5-sonnet","provider":"anthropic","license":"proprietary","training_allowed":true}]},"consent":{"purposes":["llm_training"]},"anonymization":{"status":"not_applicable"},"review":{"status":"approved"}}`
	rec, err = record.ParseLine([]byte(bad))
	if err != nil {
		t.Fatal(err)
	}
	if err := record.Validate(rec); err == nil {
		t.Fatal("frontier record must be rejected")
	}
}

func TestRetrievalQueryGeneratorRequired(t *testing.T) {
	ok := `{"id":"r1","contract":"llm-trainer/v1","type":"retrieval","query":{"text":"What is YSELF?","generator":"human_edit"},"positives":[{"text":"A personal page."}],"provenance":{"turns":[{"target":"query","model":"human_edit","provider":"local","license":"user-content","training_allowed":true}]},"consent":{"purposes":["llm_training"]},"anonymization":{"status":"redacted"},"review":{"status":"approved"}}`
	if _, err := record.ValidateJSON([]byte(ok)); err != nil {
		t.Fatal(err)
	}
	noGen := `{"id":"r2","contract":"llm-trainer/v1","type":"retrieval","query":{"text":"Q"},"positives":[{"text":"A"}],"provenance":{"turns":[{"target":"query","model":"human_edit","training_allowed":true}]},"consent":{"purposes":["llm_training"]},"anonymization":{"status":"redacted"},"review":{"status":"approved"}}`
	if _, err := record.ValidateJSON([]byte(noGen)); err == nil {
		t.Fatal("query without generator must fail")
	}
}

func TestDPORequiresChosenRejected(t *testing.T) {
	line := `{"id":"3","contract":"llm-trainer/v1","type":"dpo","messages":[{"role":"user","content":"Q"}],"provenance":{"turns":[{"model":"human_edit","provider":"local","training_allowed":true}]}}`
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

func TestMissingAndUnknownContractRejected(t *testing.T) {
	missing := `{"id":"1","type":"sft","messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"A","generator":"Qwen/Qwen3-1.7B"}],"provenance":{"turns":[{"message_index":1,"target":"messages","model":"Qwen/Qwen3-1.7B","provider":"local","license":"Apache-2.0","training_allowed":true}]},"consent":{"purposes":["llm_training"]},"anonymization":{"status":"redacted"},"review":{"status":"approved"}}`
	if _, err := record.ValidateJSON([]byte(missing)); err == nil {
		t.Fatal("missing contract must be rejected")
	}
	old := `{"id":"1","contract":"1.0","type":"sft","messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"A","generator":"Qwen/Qwen3-1.7B"}],"provenance":{"turns":[{"message_index":1,"target":"messages","model":"Qwen/Qwen3-1.7B","provider":"local","license":"Apache-2.0","training_allowed":true}]},"consent":{"purposes":["llm_training"]},"anonymization":{"status":"redacted"},"review":{"status":"approved"}}`
	if _, err := record.ValidateJSON([]byte(old)); err == nil {
		t.Fatal("unknown contract must be rejected")
	}
}

func TestUnknownPropertyAndDuplicateKeyRejected(t *testing.T) {
	extra := `{"id":"1","contract":"llm-trainer/v1","type":"sft","messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"A","generator":"Qwen/Qwen3-1.7B"}],"provenance":{"turns":[{"message_index":1,"target":"messages","model":"Qwen/Qwen3-1.7B","provider":"local","license":"Apache-2.0","training_allowed":true}]},"consent":{"purposes":["llm_training"]},"anonymization":{"status":"redacted"},"review":{"status":"approved"},"notAField":true}`
	if _, err := record.ValidateJSON([]byte(extra)); err == nil {
		t.Fatal("unknown property must be rejected")
	}
	dup := `{"id":"1","id":"2","contract":"llm-trainer/v1","type":"sft","messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"A","generator":"Qwen/Qwen3-1.7B"}],"provenance":{"turns":[{"message_index":1,"target":"messages","model":"Qwen/Qwen3-1.7B","provider":"local","license":"Apache-2.0","training_allowed":true}]},"consent":{"purposes":["llm_training"]},"anonymization":{"status":"redacted"},"review":{"status":"approved"}}`
	if _, err := record.ParseLine([]byte(dup)); err == nil {
		t.Fatal("duplicate key must be rejected")
	}
}
