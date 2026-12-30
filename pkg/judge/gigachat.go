package judge

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"
)

const (
	GigaChatName    = "gigachat-4-708b"
	defaultEndpoint = "https://foundation-models.api.cloud.ru/v1"
	defaultModel    = "GigaChat/GigaChat-4-708B-A41"
)

// GigaChat scores outputs through the Cloud.ru OpenAI-compatible Foundation Models API.
// The key is read from CLOUDRU_API_KEY and is never logged.
type GigaChat struct {
	Endpoint string
	Model    string
	APIKey   string
	Client   *http.Client
}

// NewGigaChat builds a client from the environment. When CLOUDRU_API_KEY is empty
// the client still constructs; Score then returns an error so callers can fall back
// to Stub (the key is currently expired).
func NewGigaChat() *GigaChat {
	ep := strings.TrimSpace(os.Getenv("CLOUDRU_BASE_URL"))
	if ep == "" {
		ep = defaultEndpoint
	}
	model := strings.TrimSpace(os.Getenv("CLOUDRU_MODEL"))
	if model == "" {
		model = defaultModel
	}
	return &GigaChat{
		Endpoint: strings.TrimRight(ep, "/"),
		Model:    model,
		APIKey:   strings.TrimSpace(os.Getenv("CLOUDRU_API_KEY")),
		Client:   &http.Client{Timeout: 60 * time.Second},
	}
}

func (g *GigaChat) Name() string { return GigaChatName }

func (g *GigaChat) Score(ctx context.Context, req Request) (Score, error) {
	if strings.TrimSpace(g.APIKey) == "" {
		return Score{}, fmt.Errorf("CLOUDRU_API_KEY is not set; use the stub judge for tests and smoke runs")
	}
	prompt := fmt.Sprintf(
		"Score the assistant output on axis %q from 0 to 1. Reply with JSON {\"value\": number, \"explanation\": string}.\nInput: %s\nExpected: %s\nOutput: %s",
		req.Axis, req.Input, req.Expected, req.Output,
	)
	body, _ := json.Marshal(map[string]any{
		"model": g.Model,
		"messages": []map[string]string{
			{"role": "system", "content": "You are a strict evaluation judge. Return only JSON."},
			{"role": "user", "content": prompt},
		},
		"temperature": 0,
	})
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, g.Endpoint+"/chat/completions", bytes.NewReader(body))
	if err != nil {
		return Score{}, err
	}
	httpReq.Header.Set("Authorization", "Bearer "+g.APIKey)
	httpReq.Header.Set("Content-Type", "application/json")
	resp, err := g.Client.Do(httpReq)
	if err != nil {
		return Score{}, err
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if resp.StatusCode >= 300 {
		return Score{}, fmt.Errorf("gigachat status %d", resp.StatusCode)
	}
	var parsed struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return Score{}, err
	}
	if len(parsed.Choices) == 0 {
		return Score{}, fmt.Errorf("gigachat empty choices")
	}
	content := parsed.Choices[0].Message.Content
	var out struct {
		Value       float64 `json:"value"`
		Explanation string  `json:"explanation"`
	}
	if err := json.Unmarshal([]byte(content), &out); err != nil {
		return Score{Axis: req.Axis, Value: 0, Explanation: content, Judge: GigaChatName}, nil
	}
	return Score{Axis: req.Axis, Value: out.Value, Explanation: out.Explanation, Judge: GigaChatName}, nil
}
