package judge

import (
	"context"
	"fmt"
)

const HumanName = "human"

// Human records an owner-supplied score. It never invents a value.
type Human struct {
	Value       float64
	Explanation string
}

func (h Human) Name() string { return HumanName }

func (h Human) Score(_ context.Context, req Request) (Score, error) {
	if h.Value < 0 || h.Value > 1 {
		return Score{}, fmt.Errorf("human score must be between 0 and 1")
	}
	exp := h.Explanation
	if exp == "" {
		exp = "human label"
	}
	return Score{Axis: req.Axis, Value: h.Value, Explanation: exp, Judge: HumanName}, nil
}
