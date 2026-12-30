package trainer

import (
	"context"
	"encoding/json"

	"github.com/fastygo/server/pkg/ports"
)

func (m *Module) handlePreview(ctx context.Context, req ports.ActionRequest) (any, error) {
	pending, err := m.listByStatus(ctx, req.Principal, req.DatasetID, ColRuns, "status", StatusPendingApproval)
	if err != nil {
		return nil, err
	}
	runs := make([]map[string]any, 0, len(pending))
	for _, rec := range pending {
		itemCount := 0
		if dsID := asString(rec.Data["datasetId"]); dsID != "" {
			if ds, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColDatasets, dsID); err == nil {
				itemCount = int(asInt64(ds.Data["itemCount"]))
			}
		}
		recipe := recipeFromData(rec.Data["recipe"])
		est := EstimateRecipe(recipe, itemCount)
		runs = append(runs, map[string]any{
			"id":               rec.ID,
			"name":             rec.Data["name"],
			"type":             rec.Data["type"],
			"baseModel":        rec.Data["baseModel"],
			"datasetId":        rec.Data["datasetId"],
			"datasetVersionId": rec.Data["datasetVersionId"],
			"status":           rec.Data["status"],
			"estimateCostUsd":  rec.Data["estimateCostUsd"],
			"estimateSeconds":  rec.Data["estimateSeconds"],
			"estimate":         est,
		})
	}
	return map[string]any{
		"kind":           "trainer-preview",
		"title":          "Training preview",
		"note":           "Estimates are planning figures, not quotes. Approve is the only path from pending_approval to queued.",
		"screens":        []string{"datasets", "dataset_items", "retrieval", "experiments", "embedding_eval", "scores", "runs", "preview", "models", "bases", "exports", "bundles"},
		"runs":           runs,
		"candidateBases": candidateBasesPayload(),
	}, nil
}

func recipeFromData(v any) Recipe {
	if v == nil {
		return SmokeRecipe()
	}
	b, err := json.Marshal(v)
	if err != nil {
		return SmokeRecipe()
	}
	var r Recipe
	if err := json.Unmarshal(b, &r); err != nil {
		return SmokeRecipe()
	}
	return defaultRecipe(r)
}
