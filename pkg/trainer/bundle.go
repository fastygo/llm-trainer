package trainer

import (
	"archive/zip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/fastygo/server/pkg/domain"
	"github.com/fastygo/server/pkg/ports"
)

func (m *Module) handleBundleCreate(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		Name        string   `json:"name"`
		ModelID     string   `json:"modelId"`
		ExportID    string   `json:"exportId"`
		DatasetIDs  []string `json:"datasetIds"`
		EvalSuiteID string   `json:"evalSuiteId"`
		Path        string   `json:"path"`
		Harness     any      `json:"harness"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil || strings.TrimSpace(in.ModelID) == "" {
		return nil, fmt.Errorf("%w: modelId is required", domain.ErrValidation)
	}
	model, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColModels, in.ModelID)
	if err != nil {
		return nil, err
	}
	name := in.Name
	if name == "" {
		name = "bundle-" + in.ModelID
	}
	var recipe any
	if runID := asString(model.Data["runId"]); runID != "" {
		if run, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColRuns, runID); err == nil {
			recipe = run.Data["recipe"]
		}
	}
	harness := in.Harness
	if harness == nil {
		harness = defaultHarness()
	}

	root := m.bundleRoot
	if root == "" {
		root = filepath.Join(os.TempDir(), "llm-trainer-bundles")
	}
	if err := os.MkdirAll(root, 0o750); err != nil {
		return nil, err
	}

	rec, err := m.svc.CreateRecord(ctx, req.Principal, req.DatasetID, ColBundles, "", map[string]any{
		"name":        name,
		"modelId":     in.ModelID,
		"exportId":    in.ExportID,
		"datasetIds":  in.DatasetIDs,
		"evalSuiteId": in.EvalSuiteID,
		"recipe":      recipe,
		"harness":     harness,
		"path":        "",
		"status":      "pending",
	})
	if err != nil {
		return nil, err
	}

	zipPath := in.Path
	if zipPath == "" {
		zipPath = filepath.Join(root, rec.ID+".zip")
	}
	manifest, packErr := m.packBundle(ctx, req, BundlePack{
		BundleID:    rec.ID,
		Name:        name,
		Model:       model,
		ExportID:    in.ExportID,
		DatasetIDs:  in.DatasetIDs,
		EvalSuiteID: in.EvalSuiteID,
		Recipe:      recipe,
		Harness:     harness,
		ZipPath:     zipPath,
	})
	status := "succeeded"
	if packErr != nil {
		status = "failed"
	}
	out, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColBundles, rec.ID, map[string]any{
		"path":   zipPath,
		"status": status,
		"harness": map[string]any{
			"spec":     harness,
			"manifest": manifest,
			"error":    errString(packErr),
		},
	}, rec.Version)
	if err != nil {
		return nil, err
	}
	if packErr != nil {
		return map[string]any{"record": out, "error": packErr.Error()}, fmt.Errorf("%w: %s", domain.ErrValidation, packErr.Error())
	}
	return map[string]any{"record": out, "manifest": manifest}, nil
}

// BundlePack is the input to the on-disk packer.
type BundlePack struct {
	BundleID    string
	Name        string
	Model       domain.Record
	ExportID    string
	DatasetIDs  []string
	EvalSuiteID string
	Recipe      any
	Harness     any
	ZipPath     string
}

func (m *Module) packBundle(ctx context.Context, req ports.ActionRequest, spec BundlePack) (map[string]any, error) {
	if err := os.MkdirAll(filepath.Dir(spec.ZipPath), 0o750); err != nil {
		return nil, err
	}
	f, err := os.Create(spec.ZipPath)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	zw := zip.NewWriter(f)

	files := []string{}
	put := func(name string, body []byte) error {
		w, err := zw.Create(name)
		if err != nil {
			return err
		}
		if _, err := w.Write(body); err != nil {
			return err
		}
		files = append(files, name)
		return nil
	}

	artifact := asString(spec.Model.Data["artifactPath"])
	if artifact == "" {
		_ = zw.Close()
		return nil, fmt.Errorf("bundle is incomplete: model has no artifactPath")
	}
	weightFiles, ggufNote, err := streamWeights(zw, artifact)
	if err != nil {
		_ = zw.Close()
		return nil, err
	}
	files = append(files, weightFiles...)

	recipeJSON, _ := json.MarshalIndent(spec.Recipe, "", "  ")
	if err := put("recipe.json", recipeJSON); err != nil {
		_ = zw.Close()
		return nil, err
	}
	var run domain.Record
	if runID := asString(spec.Model.Data["runId"]); runID != "" {
		run, _ = m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColRuns, runID)
	}
	idx := IndexingRecipeFromRun(spec.Model, run)
	idxJSON, _ := json.MarshalIndent(idx, "", "  ")
	if err := put("indexing_recipe.json", idxJSON); err != nil {
		_ = zw.Close()
		return nil, err
	}
	harnessJSON, _ := json.MarshalIndent(spec.Harness, "", "  ")
	if err := put("harness.json", harnessJSON); err != nil {
		_ = zw.Close()
		return nil, err
	}

	for _, dsID := range spec.DatasetIDs {
		items, err := m.queryAll(ctx, req.Principal, req.DatasetID, ColDatasetItems, map[string]string{"datasetId": dsID})
		if err != nil {
			_ = zw.Close()
			return nil, err
		}
		var b strings.Builder
		for _, rec := range items {
			payload := rec.Data["payload"]
			if payload == nil {
				payload = rec.Data
			}
			line, _ := json.Marshal(payload)
			b.Write(line)
			b.WriteByte('\n')
		}
		if err := put("datasets/"+dsID+".jsonl", []byte(b.String())); err != nil {
			_ = zw.Close()
			return nil, err
		}
	}

	if spec.EvalSuiteID != "" {
		if suite, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColEvalSuites, spec.EvalSuiteID); err == nil {
			body, _ := json.MarshalIndent(suite.Data, "", "  ")
			if err := put("eval/suite.json", body); err != nil {
				_ = zw.Close()
				return nil, err
			}
		}
		evalCases, err := m.queryAll(ctx, req.Principal, req.DatasetID, ColEvalCases, map[string]string{"suiteId": spec.EvalSuiteID})
		if err != nil {
			_ = zw.Close()
			return nil, err
		}
		var b strings.Builder
		for _, rec := range evalCases {
			line, _ := json.Marshal(map[string]any{"id": rec.ID, "data": rec.Data})
			b.Write(line)
			b.WriteByte('\n')
		}
		if err := put("eval/cases.jsonl", []byte(b.String())); err != nil {
			_ = zw.Close()
			return nil, err
		}
	}

	manifest := map[string]any{
		"name":        spec.Name,
		"bundleId":    spec.BundleID,
		"modelId":     spec.Model.ID,
		"baseModel":   spec.Model.Data["baseModel"],
		"quant":       spec.Model.Data["quant"],
		"exportId":    spec.ExportID,
		"datasetIds":  spec.DatasetIDs,
		"evalSuiteId": spec.EvalSuiteID,
		"gguf":        ggufNote,
		"files":       files,
		"packedAt":    m.clock().Format("2006-01-02T15:04:05Z07:00"),
	}
	manJSON, _ := json.MarshalIndent(manifest, "", "  ")
	if err := put("MANIFEST.json", manJSON); err != nil {
		_ = zw.Close()
		return nil, err
	}
	if err := zw.Close(); err != nil {
		return nil, err
	}
	sum, err := sha256File(spec.ZipPath)
	if err != nil {
		return manifest, nil
	}
	manifest["sha256"] = sum
	return manifest, nil
}

func streamWeights(zw *zip.Writer, artifact string) ([]string, string, error) {
	info, err := os.Stat(artifact)
	if err != nil {
		return nil, "", fmt.Errorf("bundle is incomplete: weights missing on disk: %w", err)
	}
	var files []string
	if info.IsDir() {
		err := filepath.Walk(artifact, func(path string, fi os.FileInfo, err error) error {
			if err != nil {
				return err
			}
			if fi.IsDir() {
				return nil
			}
			rel, err := filepath.Rel(artifact, path)
			if err != nil {
				return err
			}
			src, err := os.Open(path)
			if err != nil {
				return err
			}
			defer src.Close()
			name := filepath.ToSlash(filepath.Join("weights", rel))
			w, err := zw.Create(name)
			if err != nil {
				return err
			}
			if _, err := io.Copy(w, src); err != nil {
				return err
			}
			files = append(files, name)
			return nil
		})
		if err != nil {
			return nil, "", err
		}
		if len(files) == 0 {
			return nil, "", fmt.Errorf("bundle is incomplete: checkpoint directory is empty")
		}
		return files, "streamed checkpoint directory", nil
	}
	src, err := os.Open(artifact)
	if err != nil {
		return nil, "", fmt.Errorf("bundle is incomplete: weights missing on disk: %w", err)
	}
	defer src.Close()
	name := "weights/" + filepath.Base(artifact)
	w, err := zw.Create(name)
	if err != nil {
		return nil, "", err
	}
	if _, err := io.Copy(w, src); err != nil {
		return nil, "", err
	}
	return []string{name}, "streamed registered artifact", nil
}

func defaultHarness() map[string]any {
	return map[string]any{
		"kind":     "agent-harness",
		"protocol": "mcp",
		"endpoint": "/mcp",
		"rest":     "/api/v1",
		"prompt":   "Use the model's chat template. Inject retrieved RAG context as a system turn labelled Context.",
		"rag":      map[string]any{"required": true, "field": "context", "injection": "system"},
		"tools":    []string{"trainer.runs.create", "trainer.preview", "trainer.runs.approve", "trainer.adapters.eval", "trainer.adapters.merge", "trainer.adapters.continue", "trainer.eval.arena", "trainer.eval.human_score", "trainer.models.promote", "trainer.bundles.create"},
		"note":     "Call REST or MCP; do not write the store from the harness.",
	}
}

func errString(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}

func sha256File(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}
