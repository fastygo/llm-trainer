package trainer_test

import (
	"context"
	"strings"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/embedder"
	"github.com/fastygo/llm-trainer/pkg/recipe"
)

func TestRecipesPresetsAndValidate(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	out, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.recipes.presets", mustJSON(t, map[string]any{}))
	if err != nil {
		t.Fatal(err)
	}
	wrap := out.(map[string]any)
	if wrap["exportQuant"] != "gguf_q8_0" {
		t.Fatalf("presets exportQuant: %v", wrap["exportQuant"])
	}
	presets, _ := wrap["presets"].([]recipe.Preset)
	if len(presets) < 4 {
		t.Fatalf("presets: %+v", wrap["presets"])
	}

	ok, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.recipes.validate", mustJSON(t, map[string]any{
		"baseModel": "Qwen/Qwen3-1.7B", "method": "lora", "exportQuant": "gguf_q8_0",
	}))
	if err != nil {
		t.Fatal(err)
	}
	if !ok.(recipe.Result).Valid {
		t.Fatalf("validate: %+v", ok)
	}

	_, err = svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.recipes.validate", mustJSON(t, map[string]any{
		"baseModel": "Qwen/Qwen3-1.7B", "method": "lora", "exportQuant": "gguf_q4_0",
	}))
	if err == nil {
		t.Fatal("Q4 recipe must fail")
	}
	if !strings.Contains(err.Error(), "Q8_0") && !strings.Contains(err.Error(), "gguf_q8_0") {
		t.Fatalf("Q4 error: %v", err)
	}

	_, err = svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.recipes.validate", mustJSON(t, map[string]any{
		"baseModel": "mistralai/Mistral-Nemo-Instruct-2407", "method": "lora",
	}))
	if err == nil || !strings.Contains(err.Error(), "8B") {
		t.Fatalf("12B must fail: %v", err)
	}
}

func TestRecipesValidateRefusesUnsupportedGgufConvert(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	_, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.recipes.validate", mustJSON(t, map[string]any{
		"baseModel": "muse-glimmer", "method": "mnrl", "exportQuant": "gguf_q8_0",
	}))
	if err == nil {
		t.Fatal("unsupported catalog entry must refuse Q8_0 recipe")
	}
	if !strings.Contains(err.Error(), "llama.cpp") && !strings.Contains(err.Error(), "ggufConvert") {
		t.Fatalf("want convert-support reason, got %v", err)
	}
}

func TestQ8RegressionFailsWhenDeltaExceedsRecipe(t *testing.T) {
	svc, mod, admin := setup(t)
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ret-ds", "createDataset": true, "jsonl": retrievalLine + retrievalVal,
	})); err != nil {
		t.Fatal(err)
	}
	modelID, adapter := succeedEmbeddingModel(t, svc, admin, "ret-ds", "emb-q8reg", false, map[string]any{
		"q8RegressionThreshold": 0.01,
	})
	mod.SetEncoder(dropEncoder{candidateDir: adapter})
	arena, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.eval.retrieval", mustJSON(t, map[string]any{
		"datasetId": "ret-ds", "modelId": modelID, "split": "validation",
	}))
	if err != nil {
		t.Fatal(err)
	}
	wrap := arena.(map[string]any)
	if wrap["passed"] == true {
		t.Fatalf("Q8 regression should fail the gate: %+v", wrap)
	}
}

type dropEncoder struct {
	candidateDir string
}

func (e dropEncoder) Encode(_ context.Context, modelPath string, items []embedder.Item) (map[string][]float64, error) {
	gguf := strings.HasSuffix(strings.ToLower(modelPath), ".gguf")
	adapter := modelPath == e.candidateDir
	out := map[string][]float64{}
	for _, it := range items {
		low := strings.ToLower(it.Text)
		pos := strings.Contains(low, "personal") || strings.Contains(low, "yself") || strings.Contains(low, "page")
		switch {
		case adapter:
			if it.Role == "query" || pos {
				out[it.ID] = []float64{1, 0}
			} else {
				out[it.ID] = []float64{0, 1}
			}
		case gguf:
			// Q8_0 ranks the relevant passage last → large MRR drop vs FP32 adapter.
			if it.Role == "query" {
				out[it.ID] = []float64{1, 0}
			} else if pos {
				out[it.ID] = []float64{0, 1}
			} else {
				out[it.ID] = []float64{1, 0}
			}
		default:
			if it.Role == "query" {
				out[it.ID] = []float64{1, 0}
			} else {
				out[it.ID] = []float64{0, 1}
			}
		}
	}
	return out, nil
}
