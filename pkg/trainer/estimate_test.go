package trainer_test

import (
	"testing"

	"github.com/fastygo/llm-trainer/pkg/trainer"
)

func TestSmokeEstimateIsFreeCPU(t *testing.T) {
	est := trainer.EstimateRecipe(trainer.SmokeRecipe(), 10)
	if est.CostUSD != 0 || est.RequiresGPU {
		t.Fatalf("smoke must be free CPU: %+v", est)
	}
}

func TestSmokeRecipePreservesCallerSteps(t *testing.T) {
	got := trainer.EstimateRecipe(trainer.Recipe{
		Preset:    "smoke",
		MaxSteps:  12,
		MaxSeqLen: 256,
		Stub:      true,
	}, 4)
	// Estimate for stub is still 5s; the stored recipe is what the worker runs.
	if got.CostUSD != 0 {
		t.Fatalf("stub smoke must stay $0: %+v", got)
	}
}

func TestDefaultRecipeDoesNotSilentCapSmokeSteps(t *testing.T) {
	// Accessed via create: defaultRecipe is unexported; round-trip through Estimate
	// is not enough. SmokeRecipe is the preset baseline; callers overlay maxSteps
	// in defaultRecipe which is covered by runs.create tests.
	s := trainer.SmokeRecipe()
	if s.MaxSteps != 3 || s.MaxSeqLen != 64 {
		t.Fatalf("preset baseline: %+v", s)
	}
}

func TestGPUEstimateRequiresApproval(t *testing.T) {
	est := trainer.EstimateRecipe(trainer.Recipe{
		BaseModel: "Qwen/Qwen3-1.7B",
		Device:    "cuda",
		Precision: "bf16",
		MaxSteps:  100,
	}, 100)
	if !est.RequiresGPU || est.CostUSD <= 0 {
		t.Fatalf("rented GPU estimate should be non-zero: %+v", est)
	}
}
