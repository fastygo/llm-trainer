package judge

import (
	"context"
	"strings"
	"unicode"
)

const StubName = "stub"

// Stub is a deterministic judge used in tests and CPU smoke runs.
// It never calls a network API.
type Stub struct{}

func (Stub) Name() string { return StubName }

func (Stub) Score(_ context.Context, req Request) (Score, error) {
	out := strings.TrimSpace(req.Output)
	s := Score{Axis: req.Axis, Judge: StubName}
	if out == "" {
		s.Value = 0
		s.Explanation = "empty output"
		return s, nil
	}
	switch req.Axis {
	case AxisRussian:
		if hasCyrillic(out) {
			s.Value = 1
			s.Explanation = "output contains Cyrillic"
		} else {
			s.Value = 0.4
			s.Explanation = "output has no Cyrillic; still readable"
		}
	case AxisRAGFaithfulness:
		if strings.TrimSpace(req.Expected) != "" && strings.EqualFold(out, strings.TrimSpace(req.Expected)) {
			s.Value = 1
			s.Explanation = "exact match with expected"
		} else if containsAny(out, req.Context) {
			s.Value = 0.8
			s.Explanation = "output overlaps provided context"
		} else if looksLikeRefusal(out) {
			s.Value = 0.7
			s.Explanation = "refusal phrasing (candidate for unanswerable)"
		} else {
			s.Value = 0.3
			s.Explanation = "no overlap with context or expected"
		}
	case AxisTone:
		if looksRude(out) {
			s.Value = 0.2
			s.Explanation = "abrupt or informal address"
		} else {
			s.Value = 0.8
			s.Explanation = "neutral polite tone"
		}
	case AxisImagery:
		if hasImage(out) {
			s.Value = 0.8
			s.Explanation = "contains a figurative turn"
		} else {
			s.Value = 0.5
			s.Explanation = "plain wording"
		}
	case AxisClarity:
		if len(out) > 800 {
			s.Value = 0.4
			s.Explanation = "overlong"
		} else {
			s.Value = 0.8
			s.Explanation = "compact"
		}
	default:
		s.Value = 0.5
		s.Explanation = "unknown axis; mid score"
	}
	return s, nil
}

func hasCyrillic(s string) bool {
	for _, r := range s {
		if unicode.Is(unicode.Cyrillic, r) {
			return true
		}
	}
	return false
}

func containsAny(out string, ctx []string) bool {
	low := strings.ToLower(out)
	for _, c := range ctx {
		c = strings.ToLower(strings.TrimSpace(c))
		if c != "" && strings.Contains(low, c) {
			return true
		}
	}
	return false
}

func looksLikeRefusal(s string) bool {
	low := strings.ToLower(s)
	return strings.Contains(low, "i don't know") || strings.Contains(low, "i do not know") || strings.Contains(low, "not in the context")
}

func looksRude(s string) bool {
	low := strings.ToLower(s)
	return strings.HasPrefix(low, "duh") || strings.Contains(low, "stupid")
}

func hasImage(s string) bool {
	low := strings.ToLower(s)
	return strings.Contains(low, "like a") || strings.Contains(low, "as if") || strings.Contains(low, "metaphor")
}
