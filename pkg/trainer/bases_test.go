package trainer_test

import (
	"context"
	"strings"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/basemodel"
	"github.com/fastygo/llm-trainer/pkg/trainer"
	"github.com/fastygo/server/pkg/domain"
	"github.com/fastygo/server/pkg/service"
)

func importFour(t *testing.T, svc *service.CoreService, admin domain.Principal) {
	t.Helper()
	if _, err := svc.ExecuteAction(context.Background(), admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ds1", "createDataset": true, "jsonl": fourTypes,
	})); err != nil {
		t.Fatal(err)
	}
}

func TestModelsBasesListsRolesAndNemoNotTrainable(t *testing.T) {
	svc, _, admin := setup(t)
	out, err := svc.ExecuteAction(context.Background(), admin, testServerDataset, "trainer.models.bases", mustJSON(t, map[string]any{}))
	if err != nil {
		t.Fatal(err)
	}
	wrap := out.(map[string]any)
	if wrap["maxTrainableParamsB"].(float64) != basemodel.MaxTrainableParamsB {
		t.Fatalf("cap: %+v", wrap["maxTrainableParamsB"])
	}
	cands := wrap["candidateBases"].([]basemodel.Entry)
	foundNemo := false
	for _, e := range cands {
		if e.ID == "mistral-nemo-12b" {
			foundNemo = true
			if e.Trainable || !e.HasRole(basemodel.RoleGenerator) {
				t.Fatalf("nemo candidate: %+v", e)
			}
		}
		if e.ID == "qwen3-1.7b" {
			t.Fatal("train_base Qwen must not be a generator candidate")
		}
	}
	if !foundNemo {
		t.Fatal("Nemo 12B must be an arena generator candidate")
	}
	trainable := wrap["trainable"].([]basemodel.Entry)
	for _, e := range trainable {
		if e.ID == "mistral-nemo-12b" {
			t.Fatal("Nemo must not be trainable")
		}
	}
}

func TestRunCreateAllowsSmallRejectsOversizeUnknownDenied(t *testing.T) {
	svc, _, admin := setup(t)
	importFour(t, svc, admin)
	ctx := context.Background()

	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.create", mustJSON(t, map[string]any{
		"type": "sft", "datasetId": "ds1",
		"recipe": map[string]any{"baseModel": "Qwen/Qwen3-1.7B", "device": "cuda", "precision": "bf16", "maxSteps": 10},
	})); err != nil {
		t.Fatalf("qwen 1.7B must be allowed: %v", err)
	}
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.create", mustJSON(t, map[string]any{
		"type": "sft", "datasetId": "ds1",
		"recipe": map[string]any{"baseModel": "google/gemma-4-E4B-it", "device": "cuda", "precision": "bf16", "maxSteps": 10},
	})); err != nil {
		t.Fatalf("gemma 4 E4B at 8B must be allowed: %v", err)
	}

	_, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.create", mustJSON(t, map[string]any{
		"type": "sft", "datasetId": "ds1",
		"recipe": map[string]any{"baseModel": "mistralai/Mistral-Nemo-Instruct-2407", "device": "cuda", "maxSteps": 10},
	}))
	if err == nil || !strings.Contains(err.Error(), "8B") {
		t.Fatalf("nemo must be refused as train_base: %v", err)
	}
	_, err = svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.create", mustJSON(t, map[string]any{
		"type": "sft", "datasetId": "ds1",
		"recipe": map[string]any{"baseModel": "google/gemma-4-12B-it", "device": "cuda", "maxSteps": 10},
	}))
	if err == nil {
		t.Fatal("gemma 4 12B must be refused as train_base")
	}
	_, err = svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.create", mustJSON(t, map[string]any{
		"type": "dpo", "datasetId": "ds1",
		"recipe": map[string]any{"baseModel": "unknown-lab/9b", "stub": true, "fromRunId": "x"},
	}))
	if err == nil || !strings.Contains(strings.ToLower(err.Error()), "not in the allowed catalog") {
		t.Fatalf("unknown: %v", err)
	}
	_, err = svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.create", mustJSON(t, map[string]any{
		"type": "sft", "datasetId": "ds1",
		"recipe": map[string]any{"baseModel": "IlyaGusev/saiga_nemo_12b", "device": "cuda"},
	}))
	if err == nil || !strings.Contains(err.Error(), "GPT-4-Turbo") {
		t.Fatalf("saiga: %v", err)
	}
	_, err = svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.create", mustJSON(t, map[string]any{
		"type": "embedding", "datasetId": "ds1",
		"recipe": map[string]any{"method": "mnrl", "baseModel": "mistral-nemo-12b", "device": "cuda"},
	}))
	if err == nil {
		t.Fatal("embedding runs must also hit the size/role gate")
	}
}

func TestRunCreateGeneratorJudgeRoles(t *testing.T) {
	svc, _, admin := setup(t)
	importFour(t, svc, admin)
	ctx := context.Background()

	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.create", mustJSON(t, map[string]any{
		"type": "sft", "datasetId": "ds1",
		"recipe": map[string]any{
			"baseModel": "Qwen/Qwen3-1.7B", "device": "cuda", "maxSteps": 4,
			"generator": "mistral-nemo-12b", "judge": "google/gemma-4-12B-it",
		},
	})); err != nil {
		t.Fatalf("medium generator/judge on a small train_base: %v", err)
	}

	_, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.create", mustJSON(t, map[string]any{
		"type": "sft", "datasetId": "ds1",
		"recipe": map[string]any{
			"baseModel": "Qwen/Qwen3-1.7B", "device": "cuda", "maxSteps": 4,
			"generator": "qwen3-1.7b",
		},
	}))
	if err == nil || !strings.Contains(err.Error(), "recipe.generator") {
		t.Fatalf("train_base cannot be recipe.generator: %v", err)
	}

	_, err = svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.create", mustJSON(t, map[string]any{
		"type": "sft", "datasetId": "ds1",
		"recipe": map[string]any{
			"baseModel": "Qwen/Qwen3-1.7B", "device": "cuda", "maxSteps": 4,
			"judge": "qwen3-1.7b",
		},
	}))
	if err == nil || !strings.Contains(err.Error(), "recipe.judge") {
		t.Fatalf("train_base cannot be recipe.judge: %v", err)
	}

	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.create", mustJSON(t, map[string]any{
		"type": "sft", "datasetId": "ds1",
		"recipe": map[string]any{
			"preset": "smoke", "stub": true, "generator": "self", "judge": "human",
		},
	})); err != nil {
		t.Fatalf("autonomous specials: %v", err)
	}
}

func TestScoreConfigRejectsTrainBaseAsJudge(t *testing.T) {
	svc, _, admin := setup(t)
	_, err := svc.ExecuteAction(context.Background(), admin, testServerDataset, "trainer.eval.score_config", mustJSON(t, map[string]any{
		"suiteId": "default-eval", "save": true,
		"config": map[string]any{"judge": "qwen3-1.7b"},
	}))
	if err == nil {
		t.Fatal("score_config must refuse a train_base as judge")
	}
	if _, err := svc.ExecuteAction(context.Background(), admin, testServerDataset, "trainer.eval.score_config", mustJSON(t, map[string]any{
		"suiteId": "default-eval", "save": true,
		"config": map[string]any{"judge": "mistral-nemo-12b"},
	})); err != nil {
		t.Fatalf("nemo is a catalog judge: %v", err)
	}
}

func TestGemma4RecipesAreLoRABF16Q8(t *testing.T) {
	for _, r := range []trainer.Recipe{trainer.Gemma4E2BRecipe(), trainer.Gemma4E4BRecipe(), trainer.Qwen31_7BRecipe()} {
		if r.Method != "lora" || r.Precision != "bf16" || r.Device != "cuda" {
			t.Fatalf("recipe: %+v", r)
		}
		est := trainer.EstimateRecipe(r, 100)
		if est.ExportQuant != "gguf_q8_0" || strings.Contains(strings.ToLower(est.Note), "q4") && !strings.Contains(est.Note, "no Q4") {
			t.Fatalf("export must be Q8_0 with no Q4: %+v", est)
		}
		if !est.RequiresGPU || est.TrainVRAMGB <= 0 || est.ExportGGUFGB <= 0 {
			t.Fatalf("GPU estimate: %+v", est)
		}
	}
	// Nemo is not a training recipe; estimating it must not advertise a train_base path as allowed.
	if v := basemodel.CheckTraining("mistral-nemo-12b", ""); v.OK {
		t.Fatal("no Nemo training recipe")
	}
}

func TestEvalCompareIncludesNemoCandidateBase(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	left, err := svc.CreateRecord(ctx, admin, testServerDataset, trainer.ColExperiments, "", map[string]any{
		"name": "a", "suiteId": "default-eval", "status": "succeeded",
		"summary": trainer.ArenaSummary{Mean: 0.5, Passed: false},
	})
	if err != nil {
		t.Fatal(err)
	}
	right, err := svc.CreateRecord(ctx, admin, testServerDataset, trainer.ColExperiments, "", map[string]any{
		"name": "b", "suiteId": "default-eval", "status": "succeeded",
		"summary": trainer.ArenaSummary{Mean: 0.6, Passed: false},
	})
	if err != nil {
		t.Fatal(err)
	}
	cmp, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.eval.compare", mustJSON(t, map[string]any{
		"leftId": left.ID, "rightId": right.ID,
	}))
	if err != nil {
		t.Fatal(err)
	}
	cands, _ := cmp.(map[string]any)["candidateBases"].([]map[string]any)
	found := false
	for _, c := range cands {
		if c["id"] == "mistral-nemo-12b" {
			found = true
		}
	}
	if !found {
		t.Fatalf("compare must list Nemo as a candidate base: %+v", cands)
	}
}
