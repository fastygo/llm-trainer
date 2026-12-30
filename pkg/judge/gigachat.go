package judge

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strconv"
	"strings"
	"time"
)

const (
	GigaChatName    = "gigachat-4-708b"
	defaultEndpoint = "https://foundation-models.api.cloud.ru/v1"
	defaultModel    = "GigaChat/GigaChat-4-708B-A41" // to be verified against the Cloud.ru catalog
)

// GigaChat scores outputs through the Cloud.ru OpenAI-compatible Foundation Models API.
// Enable with LLMTRAINER_JUDGE=gigachat and CLOUDRU_API_KEY. The key is never logged.
type GigaChat struct {
	Endpoint string
	Model    string
	APIKey   string
	Client   *http.Client
}

// NewGigaChat builds a client from Cloud.ru env vars.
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

func axisRubric(axis string) string {
	switch axis {
	case AxisRussian:
		return "Russian: natural Russian, correct grammar, no mixed-language filler."
	case AxisRAGFaithfulness:
		return "RAG faithfulness: claims are supported by the retrieved context; no hallucination."
	case AxisTone:
		return "Tone: Mine vs Everyone — personal, calm, not salesy."
	case AxisImagery:
		return "Imagery: concrete pictures, not abstract slogans."
	case AxisClarity:
		return "Clarity: one idea per sentence, no hedging pile-up."
	default:
		return "Overall quality from 0 to 1."
	}
}

func (g *GigaChat) Score(ctx context.Context, req Request) (Score, error) {
	if strings.TrimSpace(g.APIKey) == "" {
		return Score{}, fmt.Errorf("CLOUDRU_API_KEY is not set; use the stub judge for tests and smoke runs")
	}
	axis := req.Axis
	if axis == "" {
		axis = AxisClarity
	}
	var b strings.Builder
	fmt.Fprintf(&b, "Score the assistant output on axis %q from 0 to 1.\nRubric: %s\n", axis, axisRubric(axis))
	fmt.Fprintf(&b, "Input: %s\nExpected: %s\nOutput: %s\n", req.Input, req.Expected, req.Output)
	if len(req.Context) > 0 {
		b.WriteString("Retrieved RAG context:\n")
		for i, c := range req.Context {
			fmt.Fprintf(&b, "- [%d] %s\n", i+1, c)
		}
	}
	b.WriteString("Reply with JSON {\"value\": number, \"explanation\": string} only.")
	content, err := g.complete(ctx, b.String())
	if err != nil {
		return Score{}, err
	}
	val, expl, err := parseScoreJSON(content)
	if err != nil {
		return Score{Axis: axis, Value: 0, Explanation: content, Judge: GigaChatName}, nil
	}
	if val < 0 {
		val = 0
	}
	if val > 1 {
		val = 1
	}
	return Score{Axis: axis, Value: val, Explanation: expl, Judge: GigaChatName}, nil
}

// ScoreAxes scores the same output on every configured axis separately.
func (g *GigaChat) ScoreAxes(ctx context.Context, req Request, axes []string) ([]Score, error) {
	if len(axes) == 0 {
		axes = AllAxes()
	}
	out := make([]Score, 0, len(axes))
	for _, axis := range axes {
		req.Axis = axis
		sc, err := g.Score(ctx, req)
		if err != nil {
			return out, err
		}
		out = append(out, sc)
	}
	return out, nil
}

func (g *GigaChat) complete(ctx context.Context, user string) (string, error) {
	if g.Client == nil {
		g.Client = &http.Client{Timeout: 60 * time.Second}
	}
	body, _ := json.Marshal(map[string]any{
		"model": g.Model,
		"messages": []map[string]string{
			{"role": "system", "content": "You are a strict evaluation judge. Return only JSON."},
			{"role": "user", "content": user},
		},
		"temperature": 0,
	})
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, g.Endpoint+"/chat/completions", bytes.NewReader(body))
	if err != nil {
		return "", err
	}
	httpReq.Header.Set("Authorization", "Bearer "+g.APIKey)
	httpReq.Header.Set("Content-Type", "application/json")
	resp, err := g.Client.Do(httpReq)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if resp.StatusCode >= 300 {
		return "", fmt.Errorf("gigachat status %d", resp.StatusCode)
	}
	var parsed struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return "", err
	}
	if len(parsed.Choices) == 0 {
		return "", fmt.Errorf("gigachat empty choices")
	}
	return parsed.Choices[0].Message.Content, nil
}

func parseScoreJSON(content string) (float64, string, error) {
	s := strings.TrimSpace(content)
	if i := strings.Index(s, "{"); i >= 0 {
		if j := strings.LastIndex(s, "}"); j > i {
			s = s[i : j+1]
		}
	}
	var out struct {
		Value       any    `json:"value"`
		Explanation string `json:"explanation"`
	}
	if err := json.Unmarshal([]byte(s), &out); err != nil {
		return 0, "", err
	}
	return coerce01(out.Value), out.Explanation, nil
}

func coerce01(v any) float64 {
	switch n := v.(type) {
	case float64:
		return n
	case json.Number:
		f, _ := n.Float64()
		return f
	case string:
		f, _ := strconv.ParseFloat(n, 64)
		return f
	default:
		return 0
	}
}
