package trainer

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"strings"

	"github.com/fastygo/llm-trainer/pkg/reindex"
	"github.com/fastygo/server/pkg/domain"
	"github.com/fastygo/server/pkg/ports"
)

func (m *Module) handleModelReindex(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		ModelID    string          `json:"modelId"`
		Backend    string          `json:"backend"`
		BaseURL    string          `json:"baseUrl"`
		Collection string          `json:"collection"`
		Dimension  int             `json:"dimension"`
		Points     []reindex.Point `json:"points"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil || strings.TrimSpace(in.ModelID) == "" {
		return nil, fmt.Errorf("%w: modelId is required", domain.ErrValidation)
	}
	model, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColModels, in.ModelID)
	if err != nil {
		return nil, err
	}
	backend := strings.ToLower(strings.TrimSpace(in.Backend))
	if backend == "" {
		backend = "pgvector"
	}
	if backend != "pgvector" && backend != "qdrant" {
		return nil, fmt.Errorf("%w: backend must be pgvector or qdrant", domain.ErrValidation)
	}
	baseURL := strings.TrimSpace(in.BaseURL)
	if env := strings.TrimSpace(os.Getenv("LLMTRAINER_REINDEX_URL")); baseURL == "" && env != "" {
		baseURL = env
	}
	// Empty URL → in-memory adapter. CI never opens a live database.
	ad := m.reindexAdapter
	if ad == nil {
		ad = reindex.Lookup(backend, baseURL)
	}
	var run domain.Record
	if runID := asString(model.Data["runId"]); runID != "" {
		run, _ = m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColRuns, runID)
	}
	recipe := IndexingRecipeFromRun(model, run)
	if in.Dimension > 0 {
		recipe.Dimension = in.Dimension
	}
	recipe.VectorBackend = backend
	if recipe.Quant == "" {
		recipe.Quant = "gguf_q8_0"
	}
	if recipe.ArtifactSHA256 == "" {
		return nil, fmt.Errorf("%w: indexing recipe requires artifactSha256 of the Q8_0 GGUF used for query serving", domain.ErrValidation)
	}
	if last, ok := model.Data["lastReindex"].(map[string]any); ok {
		existing := reindex.IndexingRecipe{
			ArtifactSHA256: asString(last["artifactSha256"]),
			Quant:          asString(last["quant"]),
		}
		if err := reindex.CheckArtifactMatch(existing, recipe); err != nil {
			return nil, fmt.Errorf("%w: %s", domain.ErrValidation, err.Error())
		}
	}
	col := in.Collection
	if col == "" {
		col = "godudy"
	}
	res, err := ad.Reindex(ctx, reindex.Spec{
		Backend:    backend,
		BaseURL:    baseURL,
		Collection: col,
		Dimension:  recipe.Dimension,
		Recipe:     recipe,
		Points:     in.Points,
	})
	if err != nil {
		return nil, err
	}
	if _, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColModels, model.ID, map[string]any{
		"lastReindex": map[string]any{
			"backend": res.Backend, "collection": res.Collection, "upserted": res.Upserted,
			"artifactSha256": recipe.ArtifactSHA256, "quant": recipe.Quant,
		},
	}, model.Version); err != nil {
		return nil, err
	}
	return map[string]any{
		"result": res,
		"recipe": recipe,
		"note":   "Owner-approved serving-side reindex. Training and eval do not require a vector database.",
	}, nil
}

func (m *Module) SetReindexAdapter(a reindex.Adapter) { m.reindexAdapter = a }
