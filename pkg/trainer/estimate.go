package trainer

import (
	"fmt"
	"strings"

	"github.com/fastygo/llm-trainer/pkg/basemodel"
)

// Recipe is the training hyperparameter blob stored on a run.
type Recipe struct {
	Preset                string   `json:"preset"`
	BaseModel             string   `json:"baseModel"`
	Method                string   `json:"method"`
	LoRAR                 int      `json:"loraR"`
	LoRAAlpha             int      `json:"loraAlpha"`
	Epochs                int      `json:"epochs"`
	MaxSteps              int      `json:"maxSteps"`
	BatchSize             int      `json:"batchSize"`
	LearningRate          float64  `json:"learningRate"`
	MaxSeqLen             int      `json:"maxSeqLen"`
	Precision             string   `json:"precision"`
	Device                string   `json:"device"`
	Stub                  bool     `json:"stub"`
	Generator             string   `json:"generator,omitempty"`
	Judge                 string   `json:"judge,omitempty"`
	FromRunID             string   `json:"fromRunId,omitempty"`
	FromAdapterID         string   `json:"fromAdapterId,omitempty"`
	PromoteThreshold      float64  `json:"promoteThreshold,omitempty"`
	MatryoshkaDims        []int    `json:"matryoshkaDims,omitempty"`
	QueryPrefix           string   `json:"queryPrefix,omitempty"`
	PassagePrefix         string   `json:"passagePrefix,omitempty"`
	Pooling               string   `json:"pooling,omitempty"`
	Normalize             bool     `json:"normalize"`
	ExportQuant           string   `json:"exportQuant,omitempty"`
	Q8RegressionThreshold float64  `json:"q8RegressionThreshold,omitempty"`
	AssistantOnlyLoss     bool     `json:"assistantOnlyLoss,omitempty"`
	TargetModules         string   `json:"targetModules,omitempty"`
	TargetModuleList      []string `json:"targetModuleList,omitempty"`
	SweepID               string   `json:"sweepId,omitempty"`
	EarlyStoppingPatience int      `json:"earlyStoppingPatience,omitempty"`
	OverfitRatio          float64  `json:"overfitRatio,omitempty"`
}

// Estimate is a planning figure, not a quote.
type Estimate struct {
	CostUSD      float64 `json:"costUsd"`
	Seconds      int     `json:"seconds"`
	Note         string  `json:"note"`
	RequiresGPU  bool    `json:"requiresGpu"`
	TrainVRAMGB  float64 `json:"trainVramGb,omitempty"`
	ExportGGUFGB float64 `json:"exportGgufGb,omitempty"`
	ExportQuant  string  `json:"exportQuant,omitempty"`
}

// SmokeRecipe is the CPU-only recipe that should finish in a few minutes
// on 8 vCPU / 15 GB RAM with SmolLM2-135M-Instruct (or the stub trainer).
func SmokeRecipe() Recipe {
	return Recipe{
		Preset:            "smoke",
		BaseModel:         "HuggingFaceTB/SmolLM2-135M-Instruct",
		Method:            "lora",
		LoRAR:             4,
		LoRAAlpha:         8,
		Epochs:            1,
		MaxSteps:          3,
		BatchSize:         1,
		LearningRate:      2e-4,
		MaxSeqLen:         64,
		Precision:         "fp32",
		Device:            "cpu",
		Stub:              false,
		ExportQuant:       "gguf_q8_0",
		AssistantOnlyLoss: true,
	}
}

// EstimateRecipe returns a conservative cost/time preview.
func EstimateRecipe(r Recipe, itemCount int) Estimate {
	if r.Preset == "smoke" || strings.EqualFold(r.Device, "cpu") || r.Stub {
		sec := 420
		if r.Stub {
			sec = 5
		}
		return Estimate{
			CostUSD:     0,
			Seconds:     sec,
			Note:        "CPU smoke: no GPU rental. Planning estimate, not a quote.",
			RequiresGPU: false,
		}
	}
	steps := r.MaxSteps
	if steps <= 0 {
		if r.Epochs <= 0 {
			r.Epochs = 1
		}
		if itemCount <= 0 {
			itemCount = 100
		}
		bs := r.BatchSize
		if bs <= 0 {
			bs = 1
		}
		steps = (itemCount * r.Epochs) / bs
		if steps < 1 {
			steps = 1
		}
	}
	// Placeholder GPU-hour rate for rented third-party GPUs.
	seconds := steps * 2
	if seconds < 60 {
		seconds = 60
	}
	hours := float64(seconds) / 3600.0
	est := Estimate{
		CostUSD:     round2(hours * 1.80),
		Seconds:     seconds,
		Note:        "Rented GPU planning estimate, not a quote. Approve before spend. LoRA BF16 → merge → GGUF Q8_0 (no Q4).",
		RequiresGPU: true,
		ExportQuant: "gguf_q8_0",
	}
	if e := basemodel.Lookup(r.BaseModel); e != nil {
		if e.ExportQuant != "" {
			est.ExportQuant = e.ExportQuant
		}
		if e.ParamsB > 0 && est.ExportQuant == "gguf_q8_0" {
			est.ExportGGUFGB = e.ParamsB // Q8_0 is ~1 byte/param
		}
		if e.HasRole(basemodel.RoleTrainBase) && e.ParamsB > 0 {
			est.TrainVRAMGB = round2(e.ParamsB*2.2 + 4)
			est.Note = fmt.Sprintf(
				"LoRA on BF16, merge, GGUF Q8_0 (~%.1f GB; no Q4). Training needs a GPU (~%.0f GB VRAM, batch 1). Planning estimate, not a quote. Approve before spend. No real GPU in CI.",
				est.ExportGGUFGB, est.TrainVRAMGB,
			)
		}
	}
	return est
}

// Qwen31_7BRecipe is the default GoDudY SFT recipe (LoRA BF16 → merge → GGUF Q8_0).
func Qwen31_7BRecipe() Recipe {
	return generationLoRARecipe("Qwen/Qwen3-1.7B", 2048)
}

// Gemma4E2BRecipe is LoRA BF16 on google/gemma-4-E2B-it (5.1B with embeddings).
func Gemma4E2BRecipe() Recipe {
	return generationLoRARecipe("google/gemma-4-E2B-it", 2048)
}

// Gemma4E4BRecipe is LoRA BF16 on google/gemma-4-E4B-it (8B with embeddings, at the cap).
func Gemma4E4BRecipe() Recipe {
	return generationLoRARecipe("google/gemma-4-E4B-it", 2048)
}

// Gemma34BRecipe is LoRA BF16 on google/gemma-3-4b-it (Gemma Terms of Use).
func Gemma34BRecipe() Recipe {
	return generationLoRARecipe("google/gemma-3-4b-it", 2048)
}

// LFMRecipe is LoRA BF16 on LiquidAI/LFM2-1.2B (LFM License 1.0).
func LFMRecipe() Recipe {
	return generationLoRARecipe("LiquidAI/LFM2-1.2B", 2048)
}

func generationLoRARecipe(base string, seq int) Recipe {
	return Recipe{
		BaseModel:             base,
		Method:                "lora",
		LoRAR:                 16,
		LoRAAlpha:             32,
		Epochs:                1,
		BatchSize:             1,
		LearningRate:          2e-4,
		MaxSeqLen:             seq,
		Precision:             "bf16",
		Device:                "cuda",
		ExportQuant:           "gguf_q8_0",
		AssistantOnlyLoss:     true,
		Q8RegressionThreshold: 0.03,
	}
}

func round2(v float64) float64 {
	return float64(int(v*100+0.5)) / 100
}

// SmokeEmbeddingRecipe is the CPU-only embedding fine-tune (MNRL, MiniLM-L6).
func SmokeEmbeddingRecipe() Recipe {
	return Recipe{
		Preset:                "smoke",
		BaseModel:             "sentence-transformers/all-MiniLM-L6-v2",
		Method:                "mnrl",
		Epochs:                1,
		MaxSteps:              24,
		BatchSize:             2,
		LearningRate:          2e-4,
		MaxSeqLen:             64,
		Precision:             "fp32",
		Device:                "cpu",
		Pooling:               "mean",
		Normalize:             true,
		Stub:                  false,
		ExportQuant:           "gguf_q8_0",
		Q8RegressionThreshold: 0.03,
	}
}

func defaultRecipe(in Recipe) Recipe {
	if in.Method == "mnrl" {
		return defaultEmbeddingRecipe(in)
	}
	if in.Preset == "" && in.BaseModel == "" && in.Device == "" {
		return SmokeRecipe()
	}
	if in.Preset == "smoke" {
		s := SmokeRecipe()
		s.Stub = in.Stub
		s.FromRunID = in.FromRunID
		s.FromAdapterID = in.FromAdapterID
		s.SweepID = in.SweepID
		s.EarlyStoppingPatience = in.EarlyStoppingPatience
		s.OverfitRatio = in.OverfitRatio
		if in.BaseModel != "" {
			s.BaseModel = in.BaseModel
		}
		if in.MaxSteps > 0 {
			s.MaxSteps = in.MaxSteps
		}
		if in.MaxSeqLen > 0 {
			s.MaxSeqLen = in.MaxSeqLen
		}
		if in.LoRAR > 0 {
			s.LoRAR = in.LoRAR
		}
		if in.LoRAAlpha > 0 {
			s.LoRAAlpha = in.LoRAAlpha
		}
		if in.Epochs > 0 {
			s.Epochs = in.Epochs
		}
		if in.BatchSize > 0 {
			s.BatchSize = in.BatchSize
		}
		if in.LearningRate > 0 {
			s.LearningRate = in.LearningRate
		}
		if in.PromoteThreshold > 0 {
			s.PromoteThreshold = in.PromoteThreshold
		}
		if in.Generator != "" {
			s.Generator = in.Generator
		}
		if in.Judge != "" {
			s.Judge = in.Judge
		}
		return s
	}
	if in.Method == "" {
		in.Method = "lora"
	}
	if in.Device == "" {
		in.Device = "cuda"
	}
	if in.Precision == "" {
		in.Precision = "bf16"
	}
	if in.LoRAR == 0 {
		in.LoRAR = 16
	}
	if in.LoRAAlpha == 0 {
		in.LoRAAlpha = 32
	}
	return in
}

func defaultEmbeddingRecipe(in Recipe) Recipe {
	if in.Preset == "" && in.BaseModel == "" && in.Device == "" {
		return SmokeEmbeddingRecipe()
	}
	if in.Preset == "smoke" {
		s := SmokeEmbeddingRecipe()
		s.Stub = in.Stub
		s.FromRunID = in.FromRunID
		s.FromAdapterID = in.FromAdapterID
		s.SweepID = in.SweepID
		s.EarlyStoppingPatience = in.EarlyStoppingPatience
		s.OverfitRatio = in.OverfitRatio
		if in.BaseModel != "" {
			s.BaseModel = in.BaseModel
		}
		if in.MaxSteps > 0 {
			s.MaxSteps = in.MaxSteps
		}
		if in.MaxSeqLen > 0 {
			s.MaxSeqLen = in.MaxSeqLen
		}
		if in.Epochs > 0 {
			s.Epochs = in.Epochs
		}
		if in.BatchSize > 0 {
			s.BatchSize = in.BatchSize
		}
		if in.LearningRate > 0 {
			s.LearningRate = in.LearningRate
		}
		if in.PromoteThreshold > 0 {
			s.PromoteThreshold = in.PromoteThreshold
		}
		if len(in.MatryoshkaDims) > 0 {
			s.MatryoshkaDims = in.MatryoshkaDims
		}
		if in.QueryPrefix != "" {
			s.QueryPrefix = in.QueryPrefix
		}
		if in.PassagePrefix != "" {
			s.PassagePrefix = in.PassagePrefix
		}
		if in.Pooling != "" {
			s.Pooling = in.Pooling
		}
		s.Normalize = true
		if in.Device != "" {
			s.Device = in.Device
		}
		return s
	}
	if in.Device == "" {
		in.Device = "cuda"
	}
	if in.Precision == "" {
		in.Precision = "fp32"
	}
	if in.Pooling == "" {
		in.Pooling = "mean"
	}
	in.Method = "mnrl"
	return in
}
