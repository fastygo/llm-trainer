package embedder

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

// Python runs worker/llm_trainer_worker/encode.py against a local checkpoint.
type Python struct {
	Bin        string
	WorkerRoot string
	Timeout    time.Duration
}

// Encode shells out to python3 -m llm_trainer_worker.encode.
func (p Python) Encode(ctx context.Context, modelPath string, items []Item) (map[string][]float64, error) {
	if strings.TrimSpace(modelPath) == "" {
		return nil, fmt.Errorf("model path is required")
	}
	if len(items) == 0 {
		return map[string][]float64{}, nil
	}
	bin := p.Bin
	if bin == "" {
		bin = "python3"
	}
	timeout := p.Timeout
	if timeout <= 0 {
		timeout = 3 * time.Minute
	}
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	payload, err := json.Marshal(map[string]any{"model": modelPath, "items": items})
	if err != nil {
		return nil, err
	}
	cmd := exec.CommandContext(ctx, bin, "-m", "llm_trainer_worker.encode")
	cmd.Stdin = bytes.NewReader(payload)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	env := os.Environ()
	if root := strings.TrimSpace(p.WorkerRoot); root != "" {
		abs, aerr := filepath.Abs(root)
		if aerr == nil {
			root = abs
		}
		env = append(env, "PYTHONPATH="+root+string(os.PathListSeparator)+os.Getenv("PYTHONPATH"))
		cmd.Dir = root
	}
	cmd.Env = env
	if err := cmd.Run(); err != nil {
		return nil, fmt.Errorf("encode %s: %w: %s", modelPath, err, strings.TrimSpace(stderr.String()))
	}
	var out struct {
		Vectors map[string][]float64 `json:"vectors"`
	}
	if err := json.Unmarshal(stdout.Bytes(), &out); err != nil {
		return nil, fmt.Errorf("encode output: %w", err)
	}
	if out.Vectors == nil {
		return nil, fmt.Errorf("encode output missing vectors")
	}
	return out.Vectors, nil
}
