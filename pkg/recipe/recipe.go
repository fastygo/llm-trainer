// Package recipe validates LoRA / MNRL training recipes against the published
// JSON Schema and the base-model catalog (8B cap, Q8_0-only, llama.cpp GGUF).
package recipe

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/fastygo/llm-trainer/contracts"
	"github.com/fastygo/llm-trainer/pkg/basemodel"
	"github.com/fastygo/llm-trainer/pkg/record"
)

const schemaPath = "llm-trainer/v1/recipe.schema.json"

// DefaultQ8RegressionThreshold is the max allowed drop of Q8_0 mean vs BF16/FP32.
const DefaultQ8RegressionThreshold = 0.03

// Result is a validation report (REST = MCP = CLI).
type Result struct {
	Valid   bool             `json:"valid"`
	Errors  []string         `json:"errors,omitempty"`
	Recipe  map[string]any   `json:"recipe,omitempty"`
	Preset  *Preset          `json:"preset,omitempty"`
	Catalog *basemodel.Entry `json:"catalog,omitempty"`
}

// Preset is a named recipe overlay with a verification status.
type Preset struct {
	ID     string         `json:"id"`
	Status string         `json:"status"` // supported | to-verify
	Note   string         `json:"note,omitempty"`
	Recipe map[string]any `json:"recipe"`
}

// SchemaJSON is the published recipe schema bytes.
func SchemaJSON() ([]byte, error) {
	return contracts.FS.ReadFile(schemaPath)
}

// Validate checks schema, exportQuant (Q8_0 only), the 8B train_base gate,
// and llama.cpp GGUF convert support for the Q8_0 path.
func Validate(raw []byte) Result {
	var inst map[string]any
	if err := json.Unmarshal(raw, &inst); err != nil {
		return Result{Errors: []string{"recipe is not valid JSON: " + err.Error()}}
	}
	return ValidateMap(inst)
}

// ValidateMap is Validate for an already-decoded object.
func ValidateMap(inst map[string]any) Result {
	res := Result{Recipe: inst}
	schema, err := SchemaJSON()
	if err != nil {
		res.Errors = append(res.Errors, err.Error())
		return res
	}
	if err := record.ValidateDocument(schema, inst); err != nil {
		res.Errors = append(res.Errors, err.Error())
	}
	base, _ := inst["baseModel"].(string)
	preset, _ := inst["preset"].(string)
	method, _ := inst["method"].(string)
	export, _ := inst["exportQuant"].(string)
	if export != "" && export != "gguf_q8_0" {
		res.Errors = append(res.Errors, fmt.Sprintf("exportQuant %q is refused; Q8_0 GGUF is the only primary serving quant (no Q4/Q5)", export))
	}
	if q4 := strings.ToLower(export); strings.Contains(q4, "q4") || strings.Contains(q4, "q5") {
		res.Errors = append(res.Errors, "Q4/Q5 GGUF presets are not allowed")
	}
	v := basemodel.CheckTraining(base, preset)
	if !v.OK {
		res.Errors = append(res.Errors, v.Reason)
	} else if v.Entry != nil {
		cp := *v.Entry
		res.Catalog = &cp
	}
	// Q8_0 path requires llama.cpp convert support (embeddings included).
	if export == "" || export == "gguf_q8_0" {
		gv := basemodel.CheckGgufConvert(base, preset)
		if !gv.OK {
			res.Errors = append(res.Errors, gv.Reason)
		}
	}
	if method == "lora" || method == "" {
		if mods, _ := inst["targetModules"].(string); mods == "explicit" {
			list, _ := inst["targetModuleList"].([]any)
			if len(list) == 0 {
				res.Errors = append(res.Errors, "targetModuleList must be a non-empty list when targetModules is explicit")
			}
		}
	}
	res.Valid = len(res.Errors) == 0
	if id := strings.TrimSpace(preset); id != "" {
		if p := LookupPreset(id); p != nil {
			cp := *p
			res.Preset = &cp
		}
	}
	return res
}

// Presets returns the per-base LoRA overlays. Untested GPU recipes are to-verify.
func Presets() []Preset {
	return []Preset{
		{
			ID:     "qwen3-1.7b",
			Status: "supported",
			Note:   "Default GoDudY train_base. LoRA BF16 → GGUF Q8_0. GPU required for training.",
			Recipe: map[string]any{
				"baseModel": "Qwen/Qwen3-1.7B", "method": "lora", "loraR": 16, "loraAlpha": 32,
				"epochs": 1, "batchSize": 1, "learningRate": 0.0002, "maxSeqLen": 2048,
				"precision": "bf16", "device": "cuda", "exportQuant": "gguf_q8_0",
				"assistantOnlyLoss": true, "targetModules": "attention",
				"q8RegressionThreshold": DefaultQ8RegressionThreshold,
			},
		},
		{
			ID:     "gemma-4-e2b",
			Status: "to-verify",
			Note:   "Gemma 4 E2B (5.1B with embeddings). Recipe untested on GPU; Q8_0 serving assumed.",
			Recipe: map[string]any{
				"baseModel": "google/gemma-4-E2B-it", "method": "lora", "loraR": 16, "loraAlpha": 32,
				"epochs": 1, "batchSize": 1, "learningRate": 0.0002, "maxSeqLen": 2048,
				"precision": "bf16", "device": "cuda", "exportQuant": "gguf_q8_0",
				"assistantOnlyLoss": true, "targetModules": "attention",
				"q8RegressionThreshold": DefaultQ8RegressionThreshold,
			},
		},
		{
			ID:     "gemma-4-e4b",
			Status: "to-verify",
			Note:   "Gemma 4 E4B (8B with embeddings, at the cap). Recipe untested on GPU.",
			Recipe: map[string]any{
				"baseModel": "google/gemma-4-E4B-it", "method": "lora", "loraR": 16, "loraAlpha": 32,
				"epochs": 1, "batchSize": 1, "learningRate": 0.0002, "maxSeqLen": 2048,
				"precision": "bf16", "device": "cuda", "exportQuant": "gguf_q8_0",
				"assistantOnlyLoss": true, "targetModules": "attention",
				"q8RegressionThreshold": DefaultQ8RegressionThreshold,
			},
		},
		{
			ID:     "lfm2-1.2b",
			Status: "to-verify",
			Note:   "Liquid LFM2-1.2B. LFM License 1.0. Recipe untested on GPU.",
			Recipe: map[string]any{
				"baseModel": "LiquidAI/LFM2-1.2B", "method": "lora", "loraR": 16, "loraAlpha": 32,
				"epochs": 1, "batchSize": 1, "learningRate": 0.0002, "maxSeqLen": 2048,
				"precision": "bf16", "device": "cuda", "exportQuant": "gguf_q8_0",
				"assistantOnlyLoss": true, "targetModules": "attention",
				"q8RegressionThreshold": DefaultQ8RegressionThreshold,
			},
		},
		{
			ID:     "smoke",
			Status: "supported",
			Note:   "CPU smoke SFT. No GPU.",
			Recipe: map[string]any{
				"preset": "smoke", "baseModel": "hf-internal-testing/tiny-random-Qwen2ForCausalLM",
				"method": "lora", "loraR": 4, "loraAlpha": 8, "epochs": 1, "maxSteps": 3,
				"batchSize": 1, "learningRate": 0.0002, "maxSeqLen": 64, "precision": "fp32",
				"device": "cpu", "exportQuant": "gguf_q8_0", "assistantOnlyLoss": true,
				"q8RegressionThreshold": DefaultQ8RegressionThreshold,
			},
		},
		{
			ID:     "smoke-embedding",
			Status: "supported",
			Note:   "CPU smoke embedding. Primary artifact GGUF Q8_0 (llama.cpp embedding mode). ONNX optional.",
			Recipe: map[string]any{
				"preset": "smoke", "baseModel": "sentence-transformers/all-MiniLM-L6-v2", "method": "mnrl",
				"epochs": 1, "maxSteps": 24, "batchSize": 2, "learningRate": 0.0002,
				"maxSeqLen": 64, "precision": "fp32", "device": "cpu", "pooling": "mean",
				"normalize": true, "exportQuant": "gguf_q8_0",
				"q8RegressionThreshold": DefaultQ8RegressionThreshold,
			},
		},
	}
}

// LookupPreset finds a preset by id (case-insensitive).
func LookupPreset(id string) *Preset {
	want := strings.ToLower(strings.TrimSpace(id))
	for _, p := range Presets() {
		if p.ID == want {
			cp := p
			return &cp
		}
	}
	return nil
}
