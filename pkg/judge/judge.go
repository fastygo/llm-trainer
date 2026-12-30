// Package judge defines the eval-judge interface used by the trainer eval suite.
package judge

import "context"

// Axes scored by a judge. One narrow judge per quality dimension.
const (
	AxisRussian         = "russian"
	AxisRAGFaithfulness = "rag_faithfulness"
	AxisTone            = "tone"
	AxisImagery         = "imagery"
	AxisClarity         = "clarity"
)

// Request is one eval case presented to a judge.
type Request struct {
	Axis     string
	Input    string
	Output   string
	Expected string
	Context  []string
}

// Score is one axis score with a short explanation.
type Score struct {
	Axis        string  `json:"axis"`
	Value       float64 `json:"value"`
	Explanation string  `json:"explanation"`
	Judge       string  `json:"judge"`
}

// Judge scores a model output on one axis.
type Judge interface {
	Name() string
	Score(ctx context.Context, req Request) (Score, error)
}

// AllAxes is the default eval-arena axes.
func AllAxes() []string {
	return []string{AxisRussian, AxisRAGFaithfulness, AxisTone, AxisImagery, AxisClarity}
}
