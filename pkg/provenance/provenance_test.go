package provenance_test

import (
	"testing"

	"github.com/fastygo/llm-trainer/pkg/provenance"
)

func turn(model string, allowed any) provenance.Turn {
	return provenance.Turn{Model: model, Provider: "test", TrainingAllowed: allowed}
}

func TestAllowList(t *testing.T) {
	ok := []string{
		"GigaChat/GigaChat-4-708B-A41",
		"gigachat-4-708b",
		"godudy-rag",
		"GoDudY",
		"human",
		"human_edit",
		"deepseek-chat",
		"mistral-small",
		"gpt-oss-120b",
		"Qwen/Qwen3-1.7B",
		"Qwen2.5-7B",
		"google/gemma-4-E2B-it",
		"google/gemma-4-12B-it",
		"muse-glimmer",
		"Muse-Glimmer",
	}
	for _, m := range ok {
		if r := provenance.CheckTurn(turn(m, true)); !r.OK {
			t.Errorf("expected allow %q, got %s", m, r.Reason)
		}
	}
}

func TestRejectFrontier(t *testing.T) {
	bad := []string{
		"claude-3.5-sonnet",
		"anthropic/claude-opus",
		"gpt-4o",
		"gpt-5",
		"openai/gpt-4.1",
		"chatgpt",
		"gemini-2.0-flash",
		"grok-3",
		"xai/grok",
		"GigaChat-4-37B",
		"sber-gigachat-freemium",
	}
	for _, m := range bad {
		r := provenance.CheckTurn(turn(m, true))
		if r.OK {
			t.Errorf("expected reject frontier %q", m)
		}
	}
}

func TestGptOssAllowedGPT4Forbidden(t *testing.T) {
	if r := provenance.CheckTurn(turn("gpt-oss-20b", true)); !r.OK {
		t.Fatalf("gpt-oss must be allowed: %s", r.Reason)
	}
	if r := provenance.CheckTurn(turn("gpt-4", true)); r.OK {
		t.Fatal("gpt-4 must be rejected")
	}
}

func TestTrainingAllowedRequired(t *testing.T) {
	if r := provenance.CheckTurn(turn("Qwen/Qwen3-1.7B", false)); r.OK {
		t.Fatal("training_allowed=false must be rejected")
	}
	if r := provenance.CheckTurn(turn("Qwen/Qwen3-1.7B", "unknown")); r.OK {
		t.Fatal("training_allowed=unknown must be rejected")
	}
	if r := provenance.CheckTurn(turn("Qwen/Qwen3-1.7B", nil)); r.OK {
		t.Fatal("missing training_allowed must be rejected")
	}
}

func TestEmptyTurnsRejected(t *testing.T) {
	if r := provenance.CheckTurns(nil); r.OK {
		t.Fatal("empty turns must be rejected")
	}
}

func TestUnknownGeneratorRejected(t *testing.T) {
	if r := provenance.CheckTurn(turn("some-random-lab-model", true)); r.OK {
		t.Fatal("unknown generator must be rejected")
	}
}

func TestGemmaAndMuseGlimmerAllowedFrontierStillBanned(t *testing.T) {
	if r := provenance.CheckTurn(turn("google/gemma-4-E4B-it", true)); !r.OK {
		t.Fatalf("gemma must be an allow-listed answer generator: %s", r.Reason)
	}
	if r := provenance.CheckTurn(turn("muse-glimmer", true)); !r.OK {
		t.Fatalf("muse-glimmer must be allowed: %s", r.Reason)
	}
	if r := provenance.CheckTurn(turn("gemini-2.0-flash", true)); r.OK {
		t.Fatal("gemini must stay banned")
	}
	if r := provenance.CheckTurn(turn("gpt-4o", true)); r.OK {
		t.Fatal("gpt-4o must stay banned")
	}
}
