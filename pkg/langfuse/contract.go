package langfuse

import (
	"encoding/json"

	"github.com/fastygo/llm-trainer/contracts"
	"github.com/fastygo/llm-trainer/pkg/record"
)

// ContractJSONL maps a Langfuse dataset item into llm-trainer/v1 JSONL.
// Validation is mandatory: missing consent, anonymization, review, or
// provenance cannot be bypassed by the adapter.
func (it DatasetItem) ContractJSONL(rec record.Record) ([]byte, error) {
	rec.Contract = contracts.ContractID
	if rec.ID == "" {
		rec.ID = it.ID
	}
	if rec.Type == "" {
		rec.Type = record.TypeConversation
	}
	if len(it.Input) > 0 {
		rec.Input = it.Input
	}
	if len(it.ExpectedOutput) > 0 {
		rec.ExpectedOutput = it.ExpectedOutput
	}
	if len(it.Metadata) > 0 {
		rec.Metadata = it.Metadata
	}
	if it.SourceTraceID != "" {
		rec.SourceTraceID = it.SourceTraceID
	}
	if it.SourceObservationID != "" {
		rec.SourceObservationID = it.SourceObservationID
	}
	raw, err := json.Marshal(rec)
	if err != nil {
		return nil, err
	}
	if _, err := record.ValidateJSON(raw); err != nil {
		return nil, err
	}
	return raw, nil
}
