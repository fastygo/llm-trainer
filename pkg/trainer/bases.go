package trainer

import (
	"context"
	"fmt"
	"strings"

	"github.com/fastygo/llm-trainer/pkg/basemodel"
	"github.com/fastygo/server/pkg/domain"
	"github.com/fastygo/server/pkg/ports"
)

func (m *Module) handleModelsBases(_ context.Context, _ ports.ActionRequest) (any, error) {
	return map[string]any{
		"models":               basemodel.Catalog(),
		"denylist":             basemodel.Denylist(),
		"trainable":            basemodel.TrainableEntries(),
		"candidateBases":       basemodel.GenerationCandidates(),
		"judges":               basemodel.EntriesWithRole(basemodel.RoleJudge),
		"exampleSynth":         basemodel.EntriesWithRole(basemodel.RoleExampleSynth),
		"roles":                []string{basemodel.RoleTrainBase, basemodel.RoleGenerator, basemodel.RoleJudge, basemodel.RoleExampleSynth},
		"maxTrainableParamsB":  basemodel.MaxTrainableParamsB,
		"defaultTrainableHint": "target ~1.7B (Qwen3-1.7B); hard cap 8B total parameters including embeddings",
		"note":                 "Small models carry train_base. Medium models (Nemo 12B, Gemma 4 12B/26B-A4B/31B, Mistral Large 3) carry generator+judge+example_synth only. Vikhr-Nemo and Saiga Nemo are denied (GPT-4-Turbo answers / Claude Sonnet labels). ggufConvert flags llama.cpp Q8_0 convert support; unsupported bases are refused on the Q8_0 path.",
	}, nil
}

func gateBaseModel(recipe Recipe) error {
	v := basemodel.CheckTraining(recipe.BaseModel, recipe.Preset)
	if v.OK {
		return nil
	}
	return fmt.Errorf("%w: %s", domain.ErrValidation, v.Reason)
}

func gateGgufConvert(base, preset string) error {
	v := basemodel.CheckGgufConvert(base, preset)
	if v.OK {
		return nil
	}
	return fmt.Errorf("%w: %s", domain.ErrValidation, v.Reason)
}

func gateRecipeRoles(recipe Recipe) error {
	if g := strings.TrimSpace(recipe.Generator); g != "" {
		v := basemodel.CheckRole(g, basemodel.RoleGenerator)
		if !v.OK {
			return fmt.Errorf("%w: recipe.generator: %s", domain.ErrValidation, v.Reason)
		}
	}
	if j := strings.TrimSpace(recipe.Judge); j != "" {
		v := basemodel.CheckRole(j, basemodel.RoleJudge)
		if !v.OK {
			return fmt.Errorf("%w: recipe.judge: %s", domain.ErrValidation, v.Reason)
		}
	}
	return nil
}

func gateJudgeName(name string) error {
	n := strings.TrimSpace(name)
	if n == "" {
		return nil
	}
	v := basemodel.CheckRole(n, basemodel.RoleJudge)
	if !v.OK {
		return fmt.Errorf("%w: judge: %s", domain.ErrValidation, v.Reason)
	}
	return nil
}

func candidateBasesPayload() []map[string]any {
	out := make([]map[string]any, 0)
	for _, e := range basemodel.GenerationCandidates() {
		out = append(out, map[string]any{
			"id":               e.ID,
			"hfRepo":           e.HFRepo,
			"license":          e.License,
			"paramsB":          e.ParamsB,
			"paramsEffectiveB": e.ParamsEffectiveB,
			"contextTokens":    e.ContextTokens,
			"chatTemplate":     e.ChatTemplate,
			"trainable":        e.Trainable,
			"roles":            e.Roles,
			"provenanceNote":   e.ProvenanceNote,
		})
	}
	return out
}
