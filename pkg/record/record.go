// Package record defines the JSONL training-record types and structural validation.
package record

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/fastygo/llm-trainer/pkg/provenance"
)

const SchemaVersion = "1.0"

// Types of JSONL records.
const (
	TypeConversation = "conversation"
	TypeFeedback     = "feedback"
	TypeSFT          = "sft"
	TypeDPO          = "dpo"
)

// Record is one JSONL line.
type Record struct {
	ID             string          `json:"id"`
	SchemaVersion  string          `json:"schema_version"`
	Type           string          `json:"type"`
	Messages       []Message       `json:"messages"`
	Context        []any           `json:"context,omitempty"`
	Chosen         []Message       `json:"chosen,omitempty"`
	Rejected       []Message       `json:"rejected,omitempty"`
	Signal         json.RawMessage `json:"signal,omitempty"`
	Source         json.RawMessage `json:"source,omitempty"`
	Provenance     Provenance      `json:"provenance"`
	Consent        json.RawMessage `json:"consent,omitempty"`
	Anonymization  json.RawMessage `json:"anonymization,omitempty"`
	Locale         string          `json:"locale,omitempty"`
	ProductArea    string          `json:"product_area,omitempty"`
	CreatedAt      string          `json:"created_at,omitempty"`
	Review         json.RawMessage `json:"review,omitempty"`
	Split          string          `json:"split,omitempty"`
	DatasetVersion string          `json:"dataset_version,omitempty"`
}

// Message is one chat turn.
type Message struct {
	Role      string `json:"role"`
	Content   string `json:"content"`
	Generator string `json:"generator,omitempty"`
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

// ParseLine decodes one JSONL line.
func ParseLine(line []byte) (Record, error) {
	var rec Record
	if err := json.Unmarshal(line, &rec); err != nil {
		return Record{}, fmt.Errorf("invalid JSON: %w", err)
	}
	return rec, nil
}

// Validate checks structure, type-specific fields, and provenance.
func Validate(rec Record) error {
	if strings.TrimSpace(rec.ID) == "" {
		return fmt.Errorf("id is required")
	}
	if rec.SchemaVersion != "" && rec.SchemaVersion != SchemaVersion {
		return fmt.Errorf("unsupported schema_version %q", rec.SchemaVersion)
	}
	switch rec.Type {
	case TypeConversation, TypeFeedback, TypeSFT, TypeDPO:
	default:
		return fmt.Errorf("type must be conversation, feedback, sft or dpo (got %q)", rec.Type)
	}
	if len(rec.Messages) == 0 {
		return fmt.Errorf("messages is required")
	}
	for i, m := range rec.Messages {
		if m.Role != "system" && m.Role != "user" && m.Role != "assistant" {
			return fmt.Errorf("messages[%d].role is invalid", i)
		}
		if strings.TrimSpace(m.Content) == "" {
			return fmt.Errorf("messages[%d].content is required", i)
		}
		if m.Role == "assistant" && strings.TrimSpace(m.Generator) != "" {
			if r := provenance.CheckTurn(provenance.Turn{Model: m.Generator, TrainingAllowed: true}); !r.OK {
				return fmt.Errorf("messages[%d].generator: %s", i, r.Reason)
			}
		}
	}
	if rec.Type == TypeDPO {
		if len(rec.Chosen) == 0 || len(rec.Rejected) == 0 {
			return fmt.Errorf("dpo records require chosen and rejected")
		}
	}
	if r := provenance.CheckTurns(rec.Provenance.Turns); !r.OK {
		return fmt.Errorf("provenance: %s", r.Reason)
	}
	return nil
}
