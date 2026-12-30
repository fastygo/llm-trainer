package trainer_test

import (
	"context"
	"errors"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/trainer"
	"github.com/fastygo/server/pkg/domain"
)

func TestAgentCannotApproveOrPromote(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ds1", "createDataset": true, "jsonl": fourTypes,
	})); err != nil {
		t.Fatal(err)
	}

	agent := domain.DefaultAgentPrincipal("mcp-agent")
	created, err := svc.ExecuteAction(ctx, agent, testServerDataset, "trainer.runs.create", mustJSON(t, map[string]any{
		"type": "sft", "datasetId": "ds1", "recipe": map[string]any{"preset": "smoke", "stub": true},
	}))
	if err != nil {
		t.Fatalf("agent must be able to create a run: %v", err)
	}
	runID := created.(map[string]any)["record"].(domain.Record).ID

	if _, err := svc.ExecuteAction(ctx, agent, testServerDataset, "trainer.preview", mustJSON(t, map[string]any{})); err != nil {
		t.Fatalf("agent must be able to preview: %v", err)
	}

	_, err = svc.ExecuteAction(ctx, agent, testServerDataset, "trainer.runs.approve", mustJSON(t, map[string]any{"runId": runID}))
	if err == nil {
		t.Fatal("agent must not approve its own run")
	}
	if !errors.Is(err, domain.ErrForbidden) {
		t.Fatalf("approve denial should be forbidden, got %v", err)
	}

	writer, err := domain.NewScopedPrincipal("writer", domain.Grant{Dataset: domain.AllDatasets, Role: domain.RoleWrite})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := svc.ExecuteAction(ctx, writer, testServerDataset, "trainer.runs.approve", mustJSON(t, map[string]any{"runId": runID})); err == nil {
		t.Fatal("RoleWrite must not approve")
	}

	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.approve", mustJSON(t, map[string]any{"runId": runID})); err != nil {
		t.Fatalf("owner/offline must approve: %v", err)
	}

	owner, err := domain.NewScopedPrincipal("owner", domain.Grant{Dataset: domain.AllDatasets, Role: domain.RoleAdmin, PII: true})
	if err != nil {
		t.Fatal(err)
	}
	created, err = svc.ExecuteAction(ctx, agent, testServerDataset, "trainer.runs.create", mustJSON(t, map[string]any{
		"type": "sft", "datasetId": "ds1", "recipe": map[string]any{"preset": "smoke", "stub": true},
	}))
	if err != nil {
		t.Fatal(err)
	}
	runID = created.(map[string]any)["record"].(domain.Record).ID
	if _, err := svc.ExecuteAction(ctx, owner, testServerDataset, "trainer.runs.approve", mustJSON(t, map[string]any{"runId": runID})); err != nil {
		t.Fatalf("RoleAdmin owner must approve: %v", err)
	}
}

func TestRunCreateUnknownDataset(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	_, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.create", mustJSON(t, map[string]any{
		"type": "sft", "datasetId": "does-not-exist", "recipe": map[string]any{"preset": "smoke", "stub": true},
	}))
	if err == nil {
		t.Fatal("creating a run against a missing dataset must fail")
	}
	if !errors.Is(err, domain.ErrNotFound) {
		t.Fatalf("want not found, got %v", err)
	}
}

func TestRunCreateEmptyTrainSetFails(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	onlyVal := `{"id":"v1","contract":"llm-trainer/v1","type":"sft","messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"A","generator":"Qwen/Qwen3-1.7B"}],"provenance":{"turns":[{"message_index":1,"target":"messages","model":"Qwen/Qwen3-1.7B","provider":"local","license":"Apache-2.0","training_allowed":true}]},"consent":{"purposes":["llm_training"]},"anonymization":{"status":"redacted"},"review":{"status":"approved"},"split":"validation"}`
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ds-val", "createDataset": true, "jsonl": onlyVal,
	})); err != nil {
		t.Fatal(err)
	}
	_, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.create", mustJSON(t, map[string]any{
		"type": "sft", "datasetId": "ds-val", "recipe": map[string]any{"preset": "smoke", "stub": true},
	}))
	if err == nil {
		t.Fatal("run with no train-split records must fail")
	}
}

func TestDPORequiresFromRunID(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ds1", "createDataset": true, "jsonl": fourTypes,
	})); err != nil {
		t.Fatal(err)
	}
	_, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.create", mustJSON(t, map[string]any{
		"type": "dpo", "datasetId": "ds1", "recipe": map[string]any{"preset": "smoke"},
	}))
	if err == nil {
		t.Fatal("non-stub DPO without fromRunId must fail")
	}
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.create", mustJSON(t, map[string]any{
		"type": "dpo", "datasetId": "ds1", "recipe": map[string]any{"preset": "smoke", "stub": true},
	})); err != nil {
		t.Fatalf("stub DPO may omit fromRunId: %v", err)
	}
}

func TestRunBindsDatasetVersion(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	imp, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ds1", "createDataset": true, "jsonl": fourTypes,
	}))
	if err != nil {
		t.Fatal(err)
	}
	versionID := imp.(trainer.ImportReport).VersionID
	created, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.create", mustJSON(t, map[string]any{
		"type": "sft", "datasetId": "ds1", "recipe": map[string]any{"preset": "smoke", "stub": true},
	}))
	if err != nil {
		t.Fatal(err)
	}
	rec := created.(map[string]any)["record"].(domain.Record)
	if rec.Data["datasetVersionId"] != versionID {
		t.Fatalf("run must bind published version %s, got %v", versionID, rec.Data["datasetVersionId"])
	}
	if rec.Data["datasetVersionHash"] == nil || rec.Data["datasetVersionHash"] == "" {
		t.Fatal("run must store dataset version hash")
	}
}
