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
		return map[string]any{"record": out, "error": packErr.Error()}, nil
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
	ggufNote := "no weights on disk; MANIFEST records the registered path"
	if artifact != "" {
		if raw, err := os.ReadFile(artifact); err == nil {
			if err := put("weights/"+filepath.Base(artifact), raw); err != nil {
				_ = zw.Close()
				return nil, err
			}
			ggufNote = "copied registered artifact"
			if len(raw) >= 4 && string(raw[:4]) == "GGUF" {
				ggufNote = "copied GGUF (Q8_0 when llama.cpp converted it; otherwise a marker)"
			}
		} else {
			ggufNote = "artifact missing on disk: " + artifact
		}
	}

	recipeJSON, _ := json.MarshalIndent(spec.Recipe, "", "  ")
	if err := put("recipe.json", recipeJSON); err != nil {
		_ = zw.Close()
		return nil, err
	}
	harnessJSON, _ := json.MarshalIndent(spec.Harness, "", "  ")
	if err := put("harness.json", harnessJSON); err != nil {
		_ = zw.Close()
		return nil, err
	}

	for _, dsID := range spec.DatasetIDs {
		page, err := m.svc.QueryRecords(ctx, req.Principal, req.DatasetID, ColDatasetItems, domain.Query{
			Filter: map[string]string{"datasetId": dsID},
			Limit:  500,
		})
		if err != nil {
			_ = zw.Close()
			return nil, err
		}
		var b strings.Builder
		for _, rec := range page.Records {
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
		page, err := m.svc.QueryRecords(ctx, req.Principal, req.DatasetID, ColEvalCases, domain.Query{
			Filter: map[string]string{"suiteId": spec.EvalSuiteID},
			Limit:  500,
		})
		if err != nil {
			_ = zw.Close()
			return nil, err
		}
		var b strings.Builder
		for _, rec := range page.Records {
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

func defaultHarness() map[string]any {
	return map[string]any{
		"kind":     "agent-harness",
		"protocol": "mcp",
		"endpoint": "/mcp",
		"rest":     "/api/v1",
		"tools":    []string{"trainer.runs.create", "trainer.runs.approve", "trainer.eval.arena", "trainer.models.promote", "trainer.bundles.create"},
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
