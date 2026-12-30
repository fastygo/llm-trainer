package judge_test

import (
	"context"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/judge"
)

func TestStubIsDeterministic(t *testing.T) {
	j := judge.Stub{}
	req := judge.Request{Axis: judge.AxisClarity, Input: "q", Output: "short answer"}
	a, err := j.Score(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	b, err := j.Score(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	if a.Value != b.Value || a.Explanation != b.Explanation {
		t.Fatalf("stub is not deterministic: %+v vs %+v", a, b)
	}
	if a.Judge != judge.StubName {
		t.Fatalf("judge name: %s", a.Judge)
	}
}

func TestStubEmptyOutput(t *testing.T) {
	s, err := judge.Stub{}.Score(context.Background(), judge.Request{Axis: judge.AxisTone, Output: ""})
	if err != nil {
		t.Fatal(err)
	}
	if s.Value != 0 {
		t.Fatalf("expected 0, got %v", s.Value)
	}
}

func TestGigaChatRequiresKey(t *testing.T) {
	g := &judge.GigaChat{Endpoint: "http://127.0.0.1:1", Model: "x", APIKey: ""}
	_, err := g.Score(context.Background(), judge.Request{Axis: judge.AxisTone, Output: "hi"})
	if err == nil {
		t.Fatal("expected error when API key is missing")
	}
}
