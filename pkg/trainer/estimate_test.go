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
