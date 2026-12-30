package trainer

import (
	"strings"
)

// Recipe is the training hyperparameter blob stored on a run.
type Recipe struct {
	Preset           string  `json:"preset"`
	BaseModel        string  `json:"baseModel"`
	Method           string  `json:"method"`
	LoRAR            int     `json:"loraR"`
	LoRAAlpha        int     `json:"loraAlpha"`
	Epochs           int     `json:"epochs"`
	MaxSteps         int     `json:"maxSteps"`
	BatchSize        int     `json:"batchSize"`
	LearningRate     float64 `json:"learningRate"`
	MaxSeqLen        int     `json:"maxSeqLen"`
	Precision        string  `json:"precision"`
	Device           string  `json:"device"`
	Stub             bool    `json:"stub"`
	FromRunID        string  `json:"fromRunId,omitempty"`
	PromoteThreshold float64 `json:"promoteThreshold,omitempty"`
	MatryoshkaDims   []int   `json:"matryoshkaDims,omitempty"`
	QueryPrefix      string  `json:"queryPrefix,omitempty"`
	PassagePrefix    string  `json:"passagePrefix,omitempty"`
	Pooling          string  `json:"pooling,omitempty"`
	Normalize        bool    `json:"normalize"`
}

// Estimate is a planning figure, not a quote.
type Estimate struct {
	CostUSD     float64 `json:"costUsd"`
	Seconds     int     `json:"seconds"`
	Note        string  `json:"note"`
	RequiresGPU bool    `json:"requiresGpu"`
}

// SmokeRecipe is the CPU-only recipe that should finish in a few minutes
// on 8 vCPU / 15 GB RAM with a tiny random Qwen-arch model (or the stub trainer).
func SmokeRecipe() Recipe {
	return Recipe{
		Preset:       "smoke",
		BaseModel:    "hf-internal-testing/tiny-random-Qwen2ForCausalLM",
		Method:       "lora",
		LoRAR:        4,
		LoRAAlpha:    8,
		Epochs:       1,
		MaxSteps:     3,
		BatchSize:    1,
		LearningRate: 2e-4,
		MaxSeqLen:    64,
		Precision:    "fp32",
		Device:       "cpu",
		Stub:         false,
	}
}

// EstimateRecipe returns a conservative cost/time preview.
func EstimateRecipe(r Recipe, itemCount int) Estimate {
	if r.Preset == "smoke" || strings.EqualFold(r.Device, "cpu") || r.Stub {
		sec := 180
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
	return Estimate{
		CostUSD:     round2(hours * 1.80),
		Seconds:     seconds,
		Note:        "Rented GPU planning estimate, not a quote. Approve before spend.",
		RequiresGPU: true,
	}
}

func round2(v float64) float64 {
	return float64(int(v*100+0.5)) / 100
}

// SmokeEmbeddingRecipe is the CPU-only embedding fine-tune (MNRL, tiny BERT).
func SmokeEmbeddingRecipe() Recipe {
	return Recipe{
		Preset:       "smoke",
		BaseModel:    "prajjwal1/bert-tiny",
		Method:       "mnrl",
		Epochs:       1,
		MaxSteps:     24,
		BatchSize:    2,
		LearningRate: 2e-4,
		MaxSeqLen:    64,
		Precision:    "fp32",
		Device:       "cpu",
		Pooling:      "mean",
		Normalize:    true,
		Stub:         false,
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
