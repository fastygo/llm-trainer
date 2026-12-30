package judge_test

import (
	"context"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/judge"
)

func TestHumanRecordsOwnerValue(t *testing.T) {
	h := judge.Human{Value: 0.8, Explanation: "clear"}
	sc, err := h.Score(context.Background(), judge.Request{Axis: judge.AxisClarity, Output: "x"})
	if err != nil {
		t.Fatal(err)
	}
	if sc.Value != 0.8 || sc.Judge != judge.HumanName {
		t.Fatalf("human score: %+v", sc)
	}
}

func TestHumanRejectsOutOfRange(t *testing.T) {
	_, err := judge.Human{Value: 1.5}.Score(context.Background(), judge.Request{Axis: judge.AxisTone})
	if err == nil {
		t.Fatal("human must not invent an in-range score")
	}
}
