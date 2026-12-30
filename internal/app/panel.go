package app

import (
	"encoding/json"
	"errors"
	"io"
	"net/http"

	"github.com/fastygo/core/panel"
	"github.com/fastygo/llm-trainer/pkg/schema"
	"github.com/fastygo/llm-trainer/pkg/trainer"
	"github.com/fastygo/server/pkg/domain"
)

var trainerPanelActions = map[string]string{
	"import-jsonl":        "trainer.import_jsonl",
	"runs-create":         "trainer.runs.create",
	"runs-approve":        "trainer.runs.approve",
	"runs-reject":         "trainer.runs.reject",
	"runs-cancel":         "trainer.runs.cancel",
	"eval-arena":          "trainer.eval.arena",
	"eval-human-score":    "trainer.eval.human_score",
	"eval-reviewer-queue": "trainer.eval.reviewer_queue",
	"eval-pairwise":       "trainer.eval.pairwise",
	"eval-rag-compare":    "trainer.eval.rag_compare",
	"preview":             "trainer.preview",
	"promote":             "trainer.models.promote",
	"rollback":            "trainer.models.rollback",
	"score-config":        "trainer.eval.score_config",
	"eval-compare":        "trainer.eval.compare",
	"langfuse-import":     "trainer.langfuse.import",
	"gpu-quote":           "trainer.gpu.quote",
	"gpu-start":           "trainer.gpu.start",
	"bundle":              "trainer.bundles.create",
}

func registerPanelRoutes(rt *Runtime) {
	if rt.Panel == nil {
		return
	}
	for name, action := range trainerPanelActions {
		action := action
		rt.Panel.HandleAPI("trainer", "POST /api/modules/trainer/{dataset}/"+name, func(w http.ResponseWriter, r *http.Request, s panel.Session) {
			body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, 8<<20))
			if err != nil {
				writeJSON(w, http.StatusBadRequest, map[string]any{"error": map[string]string{"message": "Could not read the request."}})
				return
			}
			if len(body) == 0 {
				body = []byte("{}")
			}
			out, err := rt.Panel.ExecuteModuleAction(r.Context(), s, r.PathValue("dataset"), action, body)
			if err != nil {
				status := http.StatusInternalServerError
				switch {
				case errors.Is(err, domain.ErrForbidden):
					status = http.StatusForbidden
				case errors.Is(err, domain.ErrNotFound):
					status = http.StatusNotFound
				case errors.Is(err, domain.ErrValidation):
					status = http.StatusUnprocessableEntity
				}
				writeJSON(w, status, map[string]any{"error": map[string]string{"message": err.Error()}})
				return
			}
			writeJSON(w, http.StatusOK, map[string]any{"action": action, "result": out})
		})
	}
	rt.Panel.HandleAPI("trainer", "GET /api/modules/trainer/{dataset}/preview", func(w http.ResponseWriter, r *http.Request, s panel.Session) {
		out, err := rt.Panel.ExecuteModuleAction(r.Context(), s, r.PathValue("dataset"), "trainer.preview", []byte("{}"))
		if err != nil {
			writeJSON(w, http.StatusInternalServerError, map[string]any{"error": map[string]string{"message": err.Error()}})
			return
		}
		writeJSON(w, http.StatusOK, out)
	})

	rt.Panel.RegisterPlugin(panel.ExternalPlugin{
		Name:  "preview",
		Label: "Training preview",
		Icon:  "sparkles",
		Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			out, err := rt.Svc.ExecuteAction(r.Context(), domain.OfflinePrincipal{}, schema.DefaultDatasetID, "trainer.preview", []byte("{}"))
			if err != nil {
				writeJSON(w, http.StatusInternalServerError, map[string]any{"error": map[string]string{"message": err.Error()}})
				return
			}
			writeJSON(w, http.StatusOK, out)
		}),
	})

	ds := schema.DefaultDatasetID
	rt.Panel.AddFieldPolicy(panel.FieldPolicy{Dataset: ds, Collection: trainer.ColRuns})
	rt.Panel.AddFieldPolicy(panel.FieldPolicy{Dataset: ds, Collection: trainer.ColDatasetItems})
	rt.Panel.AddFieldPolicy(panel.FieldPolicy{Dataset: ds, Collection: trainer.ColModels})
	rt.Panel.AddFieldPolicy(panel.FieldPolicy{Dataset: ds, Collection: trainer.ColExports})
	rt.Panel.AddFieldPolicy(panel.FieldPolicy{Dataset: ds, Collection: trainer.ColBundles})

	badge := func(col string, fields ...string) {
		hints := map[string]panel.FieldDisplayHint{}
		for _, f := range fields {
			hints[f] = panel.FieldDisplayHint{Display: "badge", Filterable: true}
		}
		rt.Panel.AddFieldPresentation(panel.FieldPresentation{Dataset: ds, Collection: col, Fields: hints})
	}
	badge(trainer.ColRuns, "status", "approvalState", "type")
	badge(trainer.ColDatasets, "status")
	badge(trainer.ColDatasetItems, "type", "reviewStatus", "split")
	badge(trainer.ColExperiments, "status")
	badge(trainer.ColScores, "axis")
	badge(trainer.ColModels, "quant")
	badge(trainer.ColExports, "status", "format")
	badge(trainer.ColBundles, "status")
	rt.Panel.AddFieldPresentation(panel.FieldPresentation{
		Dataset: ds, Collection: trainer.ColRuns,
		Fields: map[string]panel.FieldDisplayHint{
			"estimateCostUsd": {Format: "money"},
		},
		FilterOrder: []string{"status", "type", "approvalState"},
	})

	rt.Panel.AddDashboard(panel.Dashboard{
		ID: "trainer", Title: "Training",
		Widgets: []panel.Widget{
			{ID: "datasets", Title: "Datasets", Type: "stat", Resource: ds + "/datasets", Query: panel.AggregateQuery{Op: "count"}},
			{ID: "runs", Title: "Runs", Type: "stat", Resource: ds + "/runs", Query: panel.AggregateQuery{Op: "count"}},
			{ID: "models", Title: "Models", Type: "stat", Resource: ds + "/models", Query: panel.AggregateQuery{Op: "count"}},
			{ID: "pending", Title: "Pending approval", Type: "stat", Resource: ds + "/runs", Query: panel.AggregateQuery{Op: "count", Filters: map[string]string{"status": trainer.StatusPendingApproval}}},
			{ID: "recent-runs", Title: "Recent runs", Type: "table", Resource: ds + "/runs", Columns: []string{"name", "type", "status", "estimateCostUsd"}, Limit: 8},
		},
	})
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}
