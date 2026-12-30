package trainer

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/fastygo/llm-trainer/pkg/recipe"
	"github.com/fastygo/server/pkg/domain"
	"github.com/fastygo/server/pkg/ports"
)

func (m *Module) handleRecipesValidate(_ context.Context, req ports.ActionRequest) (any, error) {
	var inst map[string]any
	if len(req.Input) > 0 && string(req.Input) != "null" {
		if err := json.Unmarshal(req.Input, &inst); err != nil {
			return nil, fmt.Errorf("%w: invalid recipe JSON", domain.ErrValidation)
		}
	}
	if wrapped, ok := inst["recipe"].(map[string]any); ok {
		inst = wrapped
	}
	if inst == nil {
		return nil, fmt.Errorf("%w: recipe object is required", domain.ErrValidation)
	}
	res := recipe.ValidateMap(inst)
	if !res.Valid {
		return res, fmt.Errorf("%w: %s", domain.ErrValidation, joinErrors(res.Errors))
	}
	return res, nil
}

func (m *Module) handleRecipesPresets(_ context.Context, _ ports.ActionRequest) (any, error) {
	return map[string]any{
		"presets":               recipe.Presets(),
		"exportQuant":           "gguf_q8_0",
		"q8RegressionThreshold": recipe.DefaultQ8RegressionThreshold,
		"note":                  "Q8_0 GGUF is the only primary serving quant for generation and embeddings. ONNX is optional/secondary. Untested GPU recipes are status to-verify.",
	}, nil
}

func joinErrors(errs []string) string {
	if len(errs) == 0 {
		return "invalid recipe"
	}
	out := errs[0]
	for i := 1; i < len(errs); i++ {
		out += "; " + errs[i]
	}
	return out
}

func gateRecipeDocument(r Recipe) error {
	raw, err := json.Marshal(r)
	if err != nil {
		return fmt.Errorf("%w: recipe: %v", domain.ErrValidation, err)
	}
	var inst map[string]any
	if err := json.Unmarshal(raw, &inst); err != nil {
		return fmt.Errorf("%w: recipe: %v", domain.ErrValidation, err)
	}
	// Drop zero-value fields so additionalProperties/minimums stay honest.
	clean := map[string]any{}
	for k, v := range inst {
		if isJSONZero(v) {
			continue
		}
		clean[k] = v
	}
	if _, ok := clean["baseModel"]; !ok {
		return fmt.Errorf("%w: recipe.baseModel is required", domain.ErrValidation)
	}
	if _, ok := clean["method"]; !ok {
		clean["method"] = "lora"
	}
	res := recipe.ValidateMap(clean)
	if !res.Valid {
		return fmt.Errorf("%w: %s", domain.ErrValidation, joinErrors(res.Errors))
	}
	return nil
}

func isJSONZero(v any) bool {
	switch t := v.(type) {
	case nil:
		return true
	case string:
		return t == ""
	case bool:
		return !t
	case float64:
		return t == 0
	case json.Number:
		f, err := t.Float64()
		return err == nil && f == 0
	case []any:
		return len(t) == 0
	case map[string]any:
		return len(t) == 0
	default:
		return false
	}
}
