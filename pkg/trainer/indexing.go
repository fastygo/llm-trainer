package trainer

import (
	"encoding/json"

	"github.com/fastygo/llm-trainer/pkg/reindex"
	"github.com/fastygo/server/pkg/domain"
)

// IndexingRecipeFromRun builds the serving-side indexing recipe from a training run.
func IndexingRecipeFromRun(model, run domain.Record) reindex.IndexingRecipe {
	raw, _ := json.Marshal(run.Data["recipe"])
	var r Recipe
	_ = json.Unmarshal(raw, &r)
	dim := 0
	if len(r.MatryoshkaDims) > 0 {
		dim = r.MatryoshkaDims[0]
	}
	chunk, overlap := 512, 50
	pool := r.Pooling
	if pool == "" {
		pool = "mean"
	}
	return reindex.IndexingRecipe{
		ModelID:       model.ID,
		ModelVersion:  asString(model.Data["runId"]),
		Dimension:     dim,
		Normalize:     r.Normalize || r.Method == "mnrl",
		Pooling:       pool,
		ChunkSize:     chunk,
		ChunkOverlap:  overlap,
		QueryPrefix:   r.QueryPrefix,
		PassagePrefix: r.PassagePrefix,
	}
}
