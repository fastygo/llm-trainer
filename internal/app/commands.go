package app

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"

	"github.com/fastygo/llm-trainer/pkg/schema"
	"github.com/fastygo/server/pkg/domain"
)

// Install creates the data directory and the default dataset.
func Install(ctx context.Context) error {
	rt, err := OpenStores(ctx)
	if err != nil {
		return err
	}
	defer rt.Close()
	if err := Seed(ctx, rt.Svc); err != nil {
		return err
	}
	if err := MountTrainer(ctx, rt.Svc); err != nil {
		return err
	}
	fmt.Fprintf(os.Stdout, "LLM Trainer is installed in %s (dataset %s).\n", DataDir(), schema.DefaultDatasetID)
	return nil
}

// ImportFile reads JSONL from path and imports it into the named training dataset.
func ImportFile(ctx context.Context, trainingDatasetID, path string, create bool) error {
	rt, err := Open(ctx, nil)
	if err != nil {
		return err
	}
	defer rt.Close()
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	raw, err := io.ReadAll(f)
	if err != nil {
		return err
	}
	payload, err := json.Marshal(map[string]any{
		"datasetId":     trainingDatasetID,
		"createDataset": create,
		"jsonl":         string(raw),
	})
	if err != nil {
		return err
	}
	out, err := rt.Svc.ExecuteAction(ctx, domain.OfflinePrincipal{}, schema.DefaultDatasetID, "trainer.import_jsonl", payload)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(out)
}
