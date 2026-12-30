package app

import (
	"encoding/json"
	"errors"
	"io"
	"net/http"

	"github.com/fastygo/core/panel"
	"github.com/fastygo/llm-trainer/pkg/schema"
	"github.com/fastygo/server/pkg/domain"
)

var trainerPanelActions = map[string]string{
	"import-jsonl": "trainer.import_jsonl",
	"runs-create":  "trainer.runs.create",
	"runs-approve": "trainer.runs.approve",
	"runs-reject":  "trainer.runs.reject",
	"runs-cancel":  "trainer.runs.cancel",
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
	rt.Panel.AddDashboard(panel.Dashboard{
		ID: "trainer", Title: "Training",
		Widgets: []panel.Widget{
			{ID: "datasets", Title: "Datasets", Type: "stat", Resource: schema.DefaultDatasetID + "/datasets", Query: panel.AggregateQuery{Op: "count"}},
			{ID: "runs", Title: "Runs", Type: "stat", Resource: schema.DefaultDatasetID + "/runs", Query: panel.AggregateQuery{Op: "count"}},
			{ID: "models", Title: "Models", Type: "stat", Resource: schema.DefaultDatasetID + "/models", Query: panel.AggregateQuery{Op: "count"}},
			{ID: "recent-runs", Title: "Recent runs", Type: "table", Resource: schema.DefaultDatasetID + "/runs", Columns: []string{"name", "type", "status"}, Limit: 8},
		},
	})
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}
