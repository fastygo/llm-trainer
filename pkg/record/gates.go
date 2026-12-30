package record

import (
	"encoding/json"
	"fmt"
	"strings"
)

// TrainingPurpose is the only consent purpose that may enter a training dataset.
const TrainingPurpose = "llm_training"

// CheckConsent requires a training purpose (llm_training or training). Other purposes alone are rejected.
func CheckConsent(raw json.RawMessage) error {
	if len(raw) == 0 {
		return fmt.Errorf("consent is required (purposes must include llm_training)")
	}
	var c struct {
		Purposes []string `json:"purposes"`
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		return fmt.Errorf("consent is invalid JSON")
	}
	for _, p := range c.Purposes {
		n := strings.ToLower(strings.TrimSpace(p))
		if n == TrainingPurpose || n == "training" {
			return nil
		}
	}
	return fmt.Errorf("consent.purposes must include llm_training")
}

// CheckAnonymization rejects missing status and status "none". not_applicable, redacted, hashed are allowed.
func CheckAnonymization(raw json.RawMessage) error {
	if len(raw) == 0 {
		return fmt.Errorf("anonymization is required (status must not be none)")
	}
	var a struct {
		Status string `json:"status"`
	}
	if err := json.Unmarshal(raw, &a); err != nil {
		return fmt.Errorf("anonymization is invalid JSON")
	}
	s := strings.ToLower(strings.TrimSpace(a.Status))
	if s == "" || s == "none" {
		return fmt.Errorf("anonymization.status must not be none")
	}
	return nil
}

// CheckReview accepts only approved records.
func CheckReview(raw json.RawMessage) error {
	if len(raw) == 0 {
		return fmt.Errorf("review.status must be approved")
	}
	var r struct {
		Status string `json:"status"`
	}
	if err := json.Unmarshal(raw, &r); err != nil {
		return fmt.Errorf("review is invalid JSON")
	}
	if strings.ToLower(strings.TrimSpace(r.Status)) != "approved" {
		return fmt.Errorf("review.status must be approved (got %q)", r.Status)
	}
	return nil
}
