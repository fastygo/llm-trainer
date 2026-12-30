package langfuse_test

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/langfuse"
	"github.com/fastygo/llm-trainer/pkg/record"
	"github.com/fastygo/llm-trainer/pkg/provenance"
)

func TestLangfuseAdapterCannotBypassContract(t *testing.T) {
	item := langfuse.DatasetItem{
		ID:                  "it1",
		Input:               json.RawMessage(`"What is YSELF?"`),
		ExpectedOutput:      json.RawMessage(`"A personal page."`),
		SourceTraceID:       "trace-1",
		SourceObservationID: "obs-1",
	}
	_, err := item.ContractJSONL(record.Record{})
	if err == nil {
		t.Fatal("Langfuse item without gates must fail contract validation")
	}

	ok := record.Record{
		Messages: []record.Message{
			{Role: "user", Content: "What is YSELF?"},
			{Role: "assistant", Content: "A personal page.", Generator: "Qwen/Qwen3-1.7B"},
		},
		Provenance: record.Provenance{Turns: []provenance.Turn{{
			MessageIndex: 1, Target: "messages", Model: "Qwen/Qwen3-1.7B",
			Provider: "local", License: "Apache-2.0", TrainingAllowed: true,
		}}},
		Consent:       json.RawMessage(`{"purposes":["llm_training"]}`),
		Anonymization: json.RawMessage(`{"status":"redacted"}`),
		Review:        json.RawMessage(`{"status":"approved"}`),
	}
	raw, err := item.ContractJSONL(ok)
	if err != nil {
		t.Fatal(err)
	}
	rec, err := record.ValidateJSON(raw)
	if err != nil {
		t.Fatal(err)
	}
	if rec.SourceTraceID != "trace-1" || rec.Type != record.TypeConversation {
		t.Fatalf("mapped record: %+v", rec)
	}

	frontier := ok
	frontier.Messages[1].Generator = "claude-3.5-sonnet"
	frontier.Provenance.Turns[0].Model = "claude-3.5-sonnet"
	_, err = item.ContractJSONL(frontier)
	if err == nil || !strings.Contains(strings.ToLower(err.Error()), "claude") {
		t.Fatalf("frontier must fail through adapter, got %v", err)
	}
}
