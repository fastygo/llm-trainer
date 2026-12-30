package trainer

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"os"
	"strings"

	"github.com/fastygo/llm-trainer/pkg/reindex"
	"github.com/fastygo/server/pkg/domain"
)

// IndexingRecipeFromRun builds the serving-side indexing recipe from a training run.
// Artifact hash + quant pin the exact Q8_0 GGUF used for query serving.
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
	quant := asString(model.Data["quant"])
	if quant == "" {
		quant = r.ExportQuant
	}
	if quant == "" {
		quant = "gguf_q8_0"
	}
	sum := asString(model.Data["artifactSha256"])
	if sum == "" {
		sum = hashArtifactFile(asString(model.Data["artifactPath"]))
	}
	return reindex.IndexingRecipe{
		ModelID:          model.ID,
		ModelVersion:     asString(model.Data["runId"]),
		Dimension:        dim,
		Normalize:        r.Normalize || r.Method == "mnrl",
		Pooling:          pool,
		ChunkSize:        chunk,
		ChunkOverlap:     overlap,
		QueryPrefix:      r.QueryPrefix,
		PassagePrefix:    r.PassagePrefix,
		ArtifactSHA256:   sum,
		Quant:            quant,
	}
}

func hashArtifactFile(path string) string {
	path = strings.TrimSpace(path)
	if path == "" {
		return ""
	}
	f, err := os.Open(path)
	if err != nil {
		return ""
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return ""
	}
	return hex.EncodeToString(h.Sum(nil))
}
