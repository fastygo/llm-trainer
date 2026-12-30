package langfuse

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"
)

// Client talks to a self-hosted Langfuse public REST API (Basic auth: publicKey:secretKey).
// BaseURL is LANGFUSE_HOST, e.g. https://langfuse.example.internal — never Langfuse Cloud.
type Client struct {
	BaseURL    string
	PublicKey  string
	SecretKey  string
	HTTPClient *http.Client
}

func (c *Client) http() *http.Client {
	if c.HTTPClient != nil {
		return c.HTTPClient
	}
	return &http.Client{Timeout: 30 * time.Second}
}

func (c *Client) get(ctx context.Context, path string, q url.Values, dest any) error {
	u := strings.TrimRight(c.BaseURL, "/") + path
	if len(q) > 0 {
		u += "?" + q.Encode()
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return err
	}
	req.SetBasicAuth(c.PublicKey, c.SecretKey)
	req.Header.Set("Accept", "application/json")
	resp, err := c.http().Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if resp.StatusCode >= 300 {
		return fmt.Errorf("langfuse %s: status %d", path, resp.StatusCode)
	}
	if dest == nil {
		return nil
	}
	return json.Unmarshal(raw, dest)
}

// Dataset is a Langfuse public dataset (subset of their v2 schema).
type Dataset struct {
	ID          string `json:"id"`
	Name        string `json:"name"`
	Description string `json:"description"`
}

// DatasetItem is one Langfuse dataset item (public field names).
type DatasetItem struct {
	ID                  string          `json:"id"`
	DatasetName         string          `json:"datasetName"`
	Input               json.RawMessage `json:"input"`
	ExpectedOutput      json.RawMessage `json:"expectedOutput"`
	Metadata            json.RawMessage `json:"metadata"`
	SourceTraceID       string          `json:"sourceTraceId"`
	SourceObservationID string          `json:"sourceObservationId"`
}

// Score is a Langfuse public score (dataType/source vocabulary).
type Score struct {
	ID        string  `json:"id"`
	Name      string  `json:"name"`
	Value     float64 `json:"value"`
	DataType  string  `json:"dataType"`
	Source    string  `json:"source"`
	Comment   string  `json:"comment"`
	TraceID   string  `json:"traceId"`
	DatasetID string  `json:"datasetId"`
}

func (c *Client) ListDatasets(ctx context.Context) ([]Dataset, error) {
	var wrap struct {
		Data []Dataset `json:"data"`
	}
	if err := c.get(ctx, "/api/public/v2/datasets", nil, &wrap); err != nil {
		return nil, err
	}
	return wrap.Data, nil
}

func (c *Client) ListDatasetItems(ctx context.Context, datasetName string) ([]DatasetItem, error) {
	var wrap struct {
		Data []DatasetItem `json:"data"`
	}
	q := url.Values{"datasetName": {datasetName}}
	if err := c.get(ctx, "/api/public/dataset-items", q, &wrap); err != nil {
		return nil, err
	}
	return wrap.Data, nil
}

func (c *Client) ListScores(ctx context.Context) ([]Score, error) {
	var wrap struct {
		Data []Score `json:"data"`
	}
	if err := c.get(ctx, "/api/public/v2/scores", nil, &wrap); err != nil {
		return nil, err
	}
	return wrap.Data, nil
}
