package trainer_test

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/trainer"
	"github.com/fastygo/server/pkg/domain"
	"github.com/fastygo/server/pkg/httpapi"
	"github.com/fastygo/server/pkg/mcp"
)

func TestAPIMCPParityImportAndApprove(t *testing.T) {
	svc, mod, _ := setup(t)
	api := httpapi.NewHandler(svc, httpapi.Config{OfflineMode: true})
	mcpH := mcp.NewHandler(svc, func(*http.Request) domain.Principal { return domain.OfflinePrincipal{} })

	if n := len(mod.MCPTools()); n < 10 {
		t.Fatalf("expected MCP tools for core operations, got %d", n)
	}

	importBody := mustJSON(t, map[string]any{
		"datasetId":     "ds1",
		"createDataset": true,
		"jsonl":         fourTypes,
	})

	restReq := httptest.NewRequest(http.MethodPost, "/api/v1/datasets/"+testServerDataset+"/actions/trainer.import_jsonl", bytes.NewReader(importBody))
	restRec := httptest.NewRecorder()
	api.ServeHTTP(restRec, restReq)
	if restRec.Code != http.StatusOK {
		t.Fatalf("REST import: %d %s", restRec.Code, restRec.Body.String())
	}
	var restRep trainer.ImportReport
	if err := json.Unmarshal(restRec.Body.Bytes(), &restRep); err != nil {
		t.Fatal(err)
	}
	if restRep.Accepted != 4 {
		t.Fatalf("REST import accepted=%d body=%s", restRep.Accepted, restRec.Body.String())
	}

	createBody := mustJSON(t, map[string]any{
		"type": "sft", "datasetId": "ds1", "recipe": map[string]any{"preset": "smoke", "stub": true},
	})
	restReq = httptest.NewRequest(http.MethodPost, "/api/v1/datasets/"+testServerDataset+"/actions/trainer.runs.create", bytes.NewReader(createBody))
	restRec = httptest.NewRecorder()
	api.ServeHTTP(restRec, restReq)
	if restRec.Code != http.StatusOK {
		t.Fatalf("REST create: %d %s", restRec.Code, restRec.Body.String())
	}
	var created struct {
		Record struct {
			ID   string         `json:"id"`
			Data map[string]any `json:"data"`
		} `json:"record"`
	}
	if err := json.Unmarshal(restRec.Body.Bytes(), &created); err != nil {
		t.Fatal(err)
	}
	if created.Record.Data["status"] != trainer.StatusPendingApproval {
		t.Fatalf("REST create status: %v", created.Record.Data["status"])
	}

	mcpBody, _ := json.Marshal(map[string]any{
		"jsonrpc": "2.0",
		"id":      1,
		"method":  "tools/call",
		"params": map[string]any{
			"name": "trainer.runs.approve",
			"arguments": map[string]any{
				"datasetId": testServerDataset,
				"input":     map[string]any{"runId": created.Record.ID},
			},
		},
	})
	mcpReq := httptest.NewRequest(http.MethodPost, "/mcp", bytes.NewReader(mcpBody))
	mcpRec := httptest.NewRecorder()
	mcpH.ServeHTTP(mcpRec, mcpReq)
	if mcpRec.Code != http.StatusOK {
		t.Fatalf("MCP approve http %d %s", mcpRec.Code, mcpRec.Body.String())
	}
	var rpc struct {
		Error  *struct{ Message string } `json:"error"`
		Result map[string]any            `json:"result"`
	}
	if err := json.Unmarshal(mcpRec.Body.Bytes(), &rpc); err != nil {
		t.Fatal(err)
	}
	if rpc.Error != nil {
		t.Fatalf("MCP approve error: %s", rpc.Error.Message)
	}
	rec, _ := rpc.Result["record"].(map[string]any)
	data, _ := rec["data"].(map[string]any)
	if data["status"] != trainer.StatusQueued {
		t.Fatalf("MCP approve should queue the run, got %+v body=%s", rpc.Result, mcpRec.Body.String())
	}

	listBody, _ := json.Marshal(map[string]any{
		"jsonrpc": "2.0", "id": 2, "method": "tools/list",
	})
	listReq := httptest.NewRequest(http.MethodPost, "/mcp", bytes.NewReader(listBody))
	listRec := httptest.NewRecorder()
	mcpH.ServeHTTP(listRec, listReq)
	if !bytes.Contains(listRec.Body.Bytes(), []byte("trainer.runs.approve")) {
		t.Fatalf("tools/list missing trainer.runs.approve: %s", listRec.Body.String())
	}
	if !bytes.Contains(listRec.Body.Bytes(), []byte("trainer.import_jsonl")) {
		t.Fatalf("tools/list missing trainer.import_jsonl: %s", listRec.Body.String())
	}
	if !bytes.Contains(listRec.Body.Bytes(), []byte("trainer.eval.arena")) {
		t.Fatalf("tools/list missing trainer.eval.arena: %s", listRec.Body.String())
	}
	if !bytes.Contains(listRec.Body.Bytes(), []byte("trainer.preview")) {
		t.Fatalf("tools/list missing trainer.preview: %s", listRec.Body.String())
	}
	if !bytes.Contains(listRec.Body.Bytes(), []byte("trainer.eval.human_score")) {
		t.Fatalf("tools/list missing trainer.eval.human_score: %s", listRec.Body.String())
	}
	if !bytes.Contains(listRec.Body.Bytes(), []byte("trainer.models.rollback")) {
		t.Fatalf("tools/list missing trainer.models.rollback: %s", listRec.Body.String())
	}
}
