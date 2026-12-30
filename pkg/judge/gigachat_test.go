package judge_test

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/judge"
)

func TestGigaChatFakeOpenAIScoresAxesAndRAG(t *testing.T) {
	var lastBody string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/chat/completions" {
			http.NotFound(w, r)
			return
		}
		if got := r.Header.Get("Authorization"); got != "Bearer test-key" {
			t.Errorf("auth: %s", got)
		}
		raw, _ := io.ReadAll(r.Body)
		lastBody = string(raw)
		axis := "clarity"
		for _, a := range judge.AllAxes() {
			if strings.Contains(lastBody, a) {
				axis = a
				break
			}
		}
		val := 0.81
		if axis == judge.AxisRAGFaithfulness {
			val = 0.9
		}
		payload, _ := json.Marshal(map[string]any{
			"choices": []map[string]any{
				{"message": map[string]string{"content": `{"value": ` + trimFloat(val) + `, "explanation": "ok ` + axis + `"}`}},
			},
		})
		w.Header().Set("Content-Type", "application/json")
		w.Write(payload)
	}))
	defer srv.Close()

	g := &judge.GigaChat{Endpoint: srv.URL, Model: "GigaChat/GigaChat-4-708B-A41", APIKey: "test-key", Client: srv.Client()}
	req := judge.Request{
		Axis:     judge.AxisRAGFaithfulness,
		Input:    "What is YSELF?",
		Expected: "A personal page.",
		Output:   "A personal page, not a network.",
		Context:  []string{"Mine vs Everyone is the UX axis."},
	}
	sc, err := g.Score(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	if sc.Judge != judge.GigaChatName || sc.Value <= 0 || sc.Axis != judge.AxisRAGFaithfulness {
		t.Fatalf("score: %+v", sc)
	}
	if !strings.Contains(lastBody, "Mine vs Everyone") {
		t.Fatalf("RAG context must be sent to the judge: %s", lastBody)
	}

	all, err := g.ScoreAxes(context.Background(), req, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(all) != len(judge.AllAxes()) {
		t.Fatalf("want %d axes, got %d", len(judge.AllAxes()), len(all))
	}
	seen := map[string]bool{}
	for _, s := range all {
		seen[s.Axis] = true
	}
	for _, a := range judge.AllAxes() {
		if !seen[a] {
			t.Errorf("missing axis %s", a)
		}
	}
}

func TestCalibrateAgainstHuman(t *testing.T) {
	pairs := []judge.CalibrationPair{
		{Axis: judge.AxisClarity, Human: 0.8, Model: 0.82},
		{Axis: judge.AxisClarity, Human: 0.7, Model: 0.74},
		{Axis: judge.AxisTone, Human: 0.6, Model: 0.5},
		{Axis: judge.AxisRussian, Human: 0.9, Model: 0.88},
		{Axis: judge.AxisRAGFaithfulness, Human: 0.85, Model: 0.8},
	}
	rep := judge.Calibrate(pairs)
	if !rep.Usable || rep.N != 5 || rep.MAE > 0.1 {
		t.Fatalf("calibration: %+v", rep)
	}
}

func trimFloat(v float64) string {
	b, _ := json.Marshal(v)
	return string(b)
}
