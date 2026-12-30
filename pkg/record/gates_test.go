package record_test

import (
	"strings"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/record"
)

func TestConsentAnonymizationReviewRequired(t *testing.T) {
	base := `{"id":"g1","contract":"llm-trainer/v1","type":"sft","messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"A","generator":"Qwen/Qwen3-1.7B"}],"provenance":{"turns":[{"message_index":1,"target":"messages","model":"Qwen/Qwen3-1.7B","provider":"local","license":"Apache-2.0","training_allowed":true}]}`

	ok := base + `,"consent":{"purposes":["llm_training"]},"anonymization":{"status":"redacted"},"review":{"status":"approved"}}`
	rec, err := record.ParseLine([]byte(ok))
	if err != nil {
		t.Fatal(err)
	}
	if err := record.Validate(rec); err != nil {
		t.Fatalf("valid gated record rejected: %v", err)
	}

	pending := base + `,"consent":{"purposes":["llm_training"]},"anonymization":{"status":"redacted"},"review":{"status":"pending","by":"auto","batchId":"b1","sampled":false,"judgeScore":0.9,"judgeModel":"stub"}}`
	if _, err := record.ValidateJSON([]byte(pending)); err != nil {
		t.Fatalf("pending review with batch fields must be valid: %v", err)
	}

	cases := []struct {
		name string
		json string
		want string
	}{
		{"no consent", base + `,"anonymization":{"status":"redacted"},"review":{"status":"approved"}}`, "consent"},
		{"wrong purpose", base + `,"consent":{"purposes":["analytics"]},"anonymization":{"status":"redacted"},"review":{"status":"approved"}}`, "llm_training"},
		{"anon none", base + `,"consent":{"purposes":["llm_training"]},"anonymization":{"status":"none"},"review":{"status":"approved"}}`, "none"},
		{"no anon", base + `,"consent":{"purposes":["llm_training"]},"review":{"status":"approved"}}`, "anonymization"},
		{"review unknown", base + `,"consent":{"purposes":["llm_training"]},"anonymization":{"status":"redacted"},"review":{"status":"shipped"}}`, "enum"},
	}
	for _, tc := range cases {
		rec, err := record.ParseLine([]byte(tc.json))
		if err != nil {
			t.Fatalf("%s parse: %v", tc.name, err)
		}
		err = record.Validate(rec)
		if err == nil {
			t.Fatalf("%s: expected rejection", tc.name)
		}
		if !strings.Contains(strings.ToLower(err.Error()), strings.ToLower(tc.want)) {
			t.Errorf("%s: want %q in %v", tc.name, tc.want, err)
		}
	}
}

func TestChosenRejectedGeneratorRequiredAndAllowListed(t *testing.T) {
	good := `{"id":"dpo1","contract":"llm-trainer/v1","type":"dpo","messages":[{"role":"user","content":"Q"}],"chosen":[{"role":"assistant","content":"yes","generator":"human_edit"}],"rejected":[{"role":"assistant","content":"no","generator":"Qwen/Qwen3-1.7B"}],"provenance":{"turns":[{"message_index":0,"target":"chosen","model":"human_edit","provider":"local","license":"user-content","training_allowed":true},{"message_index":0,"target":"rejected","model":"Qwen/Qwen3-1.7B","provider":"local","license":"Apache-2.0","training_allowed":true}]},"consent":{"purposes":["llm_training"]},"anonymization":{"status":"not_applicable"},"review":{"status":"approved"}}`
	rec, err := record.ParseLine([]byte(good))
	if err != nil {
		t.Fatal(err)
	}
	if err := record.Validate(rec); err != nil {
		t.Fatalf("valid dpo rejected: %v", err)
	}

	noGen := `{"id":"dpo2","contract":"llm-trainer/v1","type":"dpo","messages":[{"role":"user","content":"Q"}],"chosen":[{"role":"assistant","content":"yes"}],"rejected":[{"role":"assistant","content":"no","generator":"Qwen/Qwen3-1.7B"}],"provenance":{"turns":[{"message_index":0,"target":"chosen","model":"human_edit","provider":"local","license":"user-content","training_allowed":true},{"message_index":0,"target":"rejected","model":"Qwen/Qwen3-1.7B","provider":"local","license":"Apache-2.0","training_allowed":true}]},"consent":{"purposes":["llm_training"]},"anonymization":{"status":"redacted"},"review":{"status":"approved"}}`
	rec, err = record.ParseLine([]byte(noGen))
	if err != nil {
		t.Fatal(err)
	}
	if err := record.Validate(rec); err == nil {
		t.Fatal("chosen without generator must be rejected")
	}

	frontierChosen := `{"id":"dpo3","contract":"llm-trainer/v1","type":"dpo","messages":[{"role":"user","content":"Q"}],"chosen":[{"role":"assistant","content":"yes","generator":"claude-3.5-sonnet"}],"rejected":[{"role":"assistant","content":"no","generator":"Qwen/Qwen3-1.7B"}],"provenance":{"turns":[{"message_index":0,"target":"chosen","model":"human_edit","provider":"local","license":"user-content","training_allowed":true},{"message_index":0,"target":"rejected","model":"Qwen/Qwen3-1.7B","provider":"local","license":"Apache-2.0","training_allowed":true}]},"consent":{"purposes":["llm_training"]},"anonymization":{"status":"redacted"},"review":{"status":"approved"}}`
	rec, err = record.ParseLine([]byte(frontierChosen))
	if err != nil {
		t.Fatal(err)
	}
	err = record.Validate(rec)
	if err == nil {
		t.Fatal("frontier generator on chosen must be forbidden")
	}
	low := strings.ToLower(err.Error())
	if !strings.Contains(low, "forbidden") && !strings.Contains(low, "claude") && !strings.Contains(low, "allow-list") {
		t.Errorf("expected frontier reason, got %v", err)
	}

	unknown := `{"id":"dpo4","contract":"llm-trainer/v1","type":"dpo","messages":[{"role":"user","content":"Q"}],"chosen":[{"role":"assistant","content":"yes","generator":"mystery-lab-9"}],"rejected":[{"role":"assistant","content":"no","generator":"Qwen/Qwen3-1.7B"}],"provenance":{"turns":[{"message_index":0,"target":"chosen","model":"human_edit","provider":"local","license":"user-content","training_allowed":true},{"message_index":0,"target":"rejected","model":"Qwen/Qwen3-1.7B","provider":"local","license":"Apache-2.0","training_allowed":true}]},"consent":{"purposes":["llm_training"]},"anonymization":{"status":"redacted"},"review":{"status":"approved"}}`
	rec, err = record.ParseLine([]byte(unknown))
	if err != nil {
		t.Fatal(err)
	}
	if err := record.Validate(rec); err == nil {
		t.Fatal("unknown generator on chosen must be forbidden")
	}
}

func TestAssistantMessageGeneratorRequired(t *testing.T) {
	line := `{"id":"s1","contract":"llm-trainer/v1","type":"sft","messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"A"}],"provenance":{"turns":[{"message_index":1,"target":"messages","model":"Qwen/Qwen3-1.7B","provider":"local","license":"Apache-2.0","training_allowed":true}]},"consent":{"purposes":["llm_training"]},"anonymization":{"status":"redacted"},"review":{"status":"approved"}}`
	rec, err := record.ParseLine([]byte(line))
	if err != nil {
		t.Fatal(err)
	}
	if err := record.Validate(rec); err == nil {
		t.Fatal("assistant turn without generator must be rejected")
	}
}
