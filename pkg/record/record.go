// Package record defines the JSONL training-record types and contract validation.
package record

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/fastygo/llm-trainer/contracts"
	"github.com/fastygo/llm-trainer/pkg/provenance"
)

// ContractID is the required value of the "contract" field.
const ContractID = contracts.ContractID

// Types of JSONL records.
const (
	TypeConversation = "conversation"
	TypeFeedback     = "feedback"
	TypeSFT          = "sft"
	TypeDPO          = "dpo"
	TypeRetrieval    = "retrieval"
)

// Record is one JSONL line (llm-trainer/v1).
type Record struct {
	Contract            string          `json:"contract"`
	ID                  string          `json:"id"`
	Type                string          `json:"type"`
	Messages            []Message       `json:"messages"`
	Chosen              []Message       `json:"chosen,omitempty"`
	Rejected            []Message       `json:"rejected,omitempty"`
	Query               *Query          `json:"query,omitempty"`
	Positives           []Passage       `json:"positives,omitempty"`
	HardNegatives       []Passage       `json:"hardNegatives,omitempty"`
	Input               json.RawMessage `json:"input,omitempty"`
	ExpectedOutput      json.RawMessage `json:"expectedOutput,omitempty"`
	Metadata            json.RawMessage `json:"metadata,omitempty"`
	SourceTraceID       string          `json:"sourceTraceId,omitempty"`
	SourceObservationID string          `json:"sourceObservationId,omitempty"`
	SessionID           string          `json:"sessionId,omitempty"`
	Observation         json.RawMessage `json:"observation,omitempty"`
	Scores              json.RawMessage `json:"scores,omitempty"`
	ScoreConfigs        json.RawMessage `json:"scoreConfigs,omitempty"`
	Context             []any           `json:"context,omitempty"`
	Signal              json.RawMessage `json:"signal,omitempty"`
	Source              json.RawMessage `json:"source,omitempty"`
	Provenance          Provenance      `json:"provenance"`
	Consent             json.RawMessage `json:"consent,omitempty"`
	Anonymization       json.RawMessage `json:"anonymization,omitempty"`
	Locale              string          `json:"locale,omitempty"`
	ProductArea         string          `json:"productArea,omitempty"`
	CreatedAt           string          `json:"createdAt,omitempty"`
	Review              json.RawMessage `json:"review,omitempty"`
	Split               string          `json:"split,omitempty"`
	DatasetVersion      string          `json:"datasetVersion,omitempty"`
}

// Message is one chat turn.
type Message struct {
	Role      string `json:"role"`
	Content   string `json:"content"`
	Generator string `json:"generator,omitempty"`
}

// Query is a retrieval query. Generator is required: synthetic queries count as answers.
type Query struct {
	Text      string `json:"text"`
	Generator string `json:"generator"`
}

// Passage is a positive or hard-negative document snippet.
type Passage struct {
	Text     string `json:"text"`
	SourceID string `json:"sourceId,omitempty"`
}

// Provenance wraps provenance turns.
type Provenance struct {
	Turns []provenance.Turn `json:"turns"`
}

// Issue is a validation error for one line.
type Issue struct {
	Line   int    `json:"line"`
	ID     string `json:"id,omitempty"`
	Reason string `json:"reason"`
}

// ParseLine decodes one JSONL line and rejects duplicate keys.
func ParseLine(line []byte) (Record, error) {
	if err := rejectDuplicateKeys(line); err != nil {
		return Record{}, err
	}
	var rec Record
	if err := json.Unmarshal(line, &rec); err != nil {
		return Record{}, fmt.Errorf("invalid JSON: %w", err)
	}
	return rec, nil
}

// ValidateJSON is the import path: duplicate keys, published JSON Schema, then provenance allow-list.
func ValidateJSON(line []byte) (Record, error) {
	if err := rejectDuplicateKeys(line); err != nil {
		return Record{}, err
	}
	var inst any
	if err := json.Unmarshal(line, &inst); err != nil {
		return Record{}, fmt.Errorf("invalid JSON: %w", err)
	}
	obj, _ := inst.(map[string]any)
	id, _ := obj["id"].(string)
	c, _ := obj["contract"].(string)
	if strings.TrimSpace(c) == "" {
		return Record{}, fmt.Errorf("id %s: missing contract (want %s)", id, ContractID)
	}
	if c != ContractID {
		return Record{}, fmt.Errorf("id %s: unknown contract %q (want %s)", id, c, ContractID)
	}
	if err := ValidateAgainstSchema(inst); err != nil {
		return Record{}, err
	}
	var rec Record
	if err := json.Unmarshal(line, &rec); err != nil {
		return Record{}, fmt.Errorf("invalid JSON: %w", err)
	}
	if err := checkProvenance(rec); err != nil {
		return Record{}, err
	}
	return rec, nil
}

// Validate checks a decoded record against the published schema and provenance rules.
func Validate(rec Record) error {
	b, err := json.Marshal(rec)
	if err != nil {
		return err
	}
	_, err = ValidateJSON(b)
	return err
}

func checkProvenance(rec Record) error {
	if r := provenance.CheckTurns(rec.Provenance.Turns); !r.OK {
		return fmt.Errorf("provenance: %s", r.Reason)
	}
	if rec.Type == TypeRetrieval {
		if rec.Query == nil || strings.TrimSpace(rec.Query.Text) == "" {
			return fmt.Errorf("query.text is required")
		}
		g := strings.TrimSpace(rec.Query.Generator)
		if g == "" {
			return fmt.Errorf("query.generator is required (synthetic queries count as answers)")
		}
		if r := provenance.CheckTurn(provenance.Turn{Model: g, TrainingAllowed: true}); !r.OK {
			return fmt.Errorf("query.generator: %s", r.Reason)
		}
	}
	if err := checkAssistantGenerators(rec.Messages, "messages"); err != nil {
		return err
	}
	if err := checkAssistantGenerators(rec.Chosen, "chosen"); err != nil {
		return err
	}
	return checkAssistantGenerators(rec.Rejected, "rejected")
}

func checkAssistantGenerators(msgs []Message, field string) error {
	for i, m := range msgs {
		if m.Role != "assistant" {
			continue
		}
		g := strings.TrimSpace(m.Generator)
		if g == "" {
			return fmt.Errorf("%s[%d].generator is required", field, i)
		}
		if r := provenance.CheckTurn(provenance.Turn{Model: g, TrainingAllowed: true}); !r.OK {
			return fmt.Errorf("%s[%d].generator: %s", field, i, r.Reason)
		}
	}
	return nil
}
