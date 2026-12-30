// Package provenance enforces the training-data origin rules for LLM Trainer.
//
// Fail-closed: an assistant turn is accepted only when training_allowed is true
// and the generator is on the allow-list. Frontier models are always rejected,
// even if a record marks them as training_allowed.
package provenance

import (
	"fmt"
	"strings"
)

// Allowed generators (normalized tokens). Matching is substring-based after normalize.
var allowedTokens = []string{
	"gigachat-4-708",
	"godudy",
	"human",
	"deepseek",
	"mistral",
	"gpt-oss",
	"qwen",
	"gemma",
	"muse-glimmer",
}

// Forbidden generators. Checked before the allow-list so a crafted name cannot sneak through.
var forbiddenTokens = []string{
	"claude",
	"anthropic",
	"sonnet",
	"gemini",
	"grok",
	"xai",
	"chatgpt",
	"openai",
	"gpt-3",
	"gpt-4",
	"gpt-5",
	"gpt-4o",
	"o1-",
	"o3-",
	"gigachat-4-37",
	"sber",
	"freemium",
}

// Turn is one assistant or teacher provenance entry from a JSONL record.
type Turn struct {
	MessageIndex    int    `json:"message_index"`
	Target          string `json:"target"`
	Model           string `json:"model"`
	Provider        string `json:"provider"`
	License         string `json:"license"`
	TrainingAllowed any    `json:"training_allowed"`
}

// Result is the outcome of checking one record.
type Result struct {
	OK     bool
	Reason string
}

// CheckTurns validates every provenance turn on a record.
func CheckTurns(turns []Turn) Result {
	if len(turns) == 0 {
		return Result{Reason: "provenance.turns is required and must not be empty"}
	}
	for i, t := range turns {
		if r := CheckTurn(t); !r.OK {
			return Result{Reason: fmt.Sprintf("turn %d: %s", i, r.Reason)}
		}
	}
	return Result{OK: true}
}

// CheckTurn validates a single provenance turn.
func CheckTurn(t Turn) Result {
	if !isTrainingAllowed(t.TrainingAllowed) {
		return Result{Reason: fmt.Sprintf("training_allowed must be true (got %v) for model %q", t.TrainingAllowed, t.Model)}
	}
	blob := strings.TrimSpace(t.Model + " " + t.Provider)
	if blob == "" {
		return Result{Reason: "model is required on every provenance turn"}
	}
	norm := normalize(blob)
	if reason, forbidden := forbiddenReason(norm); forbidden {
		return Result{Reason: reason}
	}
	if !allowed(norm) {
		return Result{Reason: fmt.Sprintf("generator %q is not on the allow-list (gigachat-4-708b, godudy-rag, human, deepseek, mistral, gpt-oss, qwen, gemma, muse-glimmer)", t.Model)}
	}
	return Result{OK: true}
}

func isTrainingAllowed(v any) bool {
	switch x := v.(type) {
	case bool:
		return x
	case string:
		return strings.EqualFold(strings.TrimSpace(x), "true")
	default:
		return false
	}
}

func normalize(s string) string {
	s = strings.ToLower(strings.TrimSpace(s))
	s = strings.ReplaceAll(s, "_", "-")
	s = strings.ReplaceAll(s, "/", "-")
	s = strings.ReplaceAll(s, " ", "-")
	return s
}

func forbiddenReason(norm string) (string, bool) {
	// gpt-oss is allowed; do not treat the letters "gpt" alone as forbidden.
	stripped := strings.ReplaceAll(norm, "gpt-oss", "ALLOWED_GPTOSS")
	for _, tok := range forbiddenTokens {
		if strings.Contains(stripped, tok) {
			return fmt.Sprintf("frontier or disallowed generator %q is forbidden in training data", tok), true
		}
	}
	return "", false
}

func allowed(norm string) bool {
	for _, tok := range allowedTokens {
		if strings.Contains(norm, tok) {
			return true
		}
	}
	return false
}
