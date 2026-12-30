package trainer_test

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/trainer"
	"github.com/fastygo/server/pkg/domain"
)

func TestRunApprovalStateMachine(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()

	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId":     "ds1",
		"createDataset": true,
		"jsonl":         fourTypes,
	})); err != nil {
		t.Fatal(err)
	}

	created, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.create", mustJSON(t, map[string]any{
		"type":      "sft",
		"datasetId": "ds1",
		"recipe":    map[string]any{"preset": "smoke", "stub": true, "maxSteps": 12, "maxSeqLen": 128},
	}))
	if err != nil {
		t.Fatal(err)
	}
	wrap := created.(map[string]any)
	rec := wrap["record"].(domain.Record)
	if rec.Data["status"] != trainer.StatusPendingApproval {
		t.Fatalf("new run must be pending_approval, got %v", rec.Data["status"])
	}
	if rec.Data["approvalState"] != trainer.ApprovalPending {
		t.Fatalf("approvalState: %v", rec.Data["approvalState"])
	}
	est := wrap["estimate"].(trainer.Estimate)
	if est.CostUSD != 0 || est.RequiresGPU {
		t.Fatalf("smoke estimate should be free CPU: %+v", est)
	}
	raw, err := json.Marshal(rec.Data["recipe"])
	if err != nil {
		t.Fatal(err)
	}
	var stored trainer.Recipe
	if err := json.Unmarshal(raw, &stored); err != nil {
		t.Fatal(err)
	}
	if stored.MaxSteps != 12 {
		t.Fatalf("stored recipe must keep caller maxSteps 12, got %d", stored.MaxSteps)
	}
	if stored.MaxSeqLen != 128 {
		t.Fatalf("stored recipe must keep caller maxSeqLen 128, got %d", stored.MaxSeqLen)
	}

	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.claim", mustJSON(t, map[string]any{
		"runId": rec.ID,
	})); err == nil {
		t.Fatal("claim before approve must fail")
	}

	approved, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.approve", mustJSON(t, map[string]any{
		"runId": rec.ID,
	}))
	if err != nil {
		t.Fatal(err)
	}
	rec = approved.(map[string]any)["record"].(domain.Record)
	if rec.Data["status"] != trainer.StatusQueued {
		t.Fatalf("after approve want queued, got %v", rec.Data["status"])
	}
	if rec.Data["approvalState"] != trainer.ApprovalApproved {
		t.Fatalf("approvalState: %v", rec.Data["approvalState"])
	}

	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.approve", mustJSON(t, map[string]any{
		"runId": rec.ID,
	})); err == nil {
		t.Fatal("second approve must fail")
	}

	rec, token := claimWithLease(t, svc, admin, "worker-1")
	if rec.Data["status"] != trainer.StatusRunning {
		t.Fatalf("claimed want running, got %v", rec.Data["status"])
	}

	reported, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.report", mustJSON(t, map[string]any{
		"runId":         rec.ID,
		"status":        "succeeded",
		"metrics":       map[string]any{"loss": 0.1},
		"artifactPath":  "artifacts/smoke/model.gguf",
		"actualSeconds": 4,
		"workerId":      "worker-1",
		"leaseToken":    token,
	}))
	if err != nil {
		t.Fatal(err)
	}
	rec = reported.(map[string]any)["record"].(domain.Record)
	if rec.Data["status"] != trainer.StatusSucceeded {
		t.Fatalf("report want succeeded, got %v", rec.Data["status"])
	}
	if rec.Data["outputModelId"] == nil || rec.Data["outputModelId"] == "" {
		t.Fatal("succeeded run should register an output model")
	}

	modelID := rec.Data["outputModelId"].(string)
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.models.promote", mustJSON(t, map[string]any{
		"modelId": modelID,
	})); err == nil {
		t.Fatal("promote before a passing arena must fail")
	}
	seedArenaCases(t, svc, admin, "holdout-v0")
	arena, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.eval.arena", mustJSON(t, map[string]any{
		"suiteId": "holdout-v0",
		"modelId": modelID,
	}))
	if err != nil {
		t.Fatal(err)
	}
	if arena.(map[string]any)["passed"].(bool) {
		t.Fatal("stub judge must not pass an arena for promote")
	}
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.models.promote", mustJSON(t, map[string]any{
		"modelId": modelID,
	})); err == nil {
		t.Fatal("stub judge must not promote")
	}
}

func TestRejectAndCancel(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ds1", "createDataset": true, "jsonl": fourTypes,
	})); err != nil {
		t.Fatal(err)
	}
	created, _ := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.create", mustJSON(t, map[string]any{
		"type": "dpo", "datasetId": "ds1", "recipe": map[string]any{"preset": "smoke", "stub": true},
	}))
	id := created.(map[string]any)["record"].(domain.Record).ID
	rejected, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.reject", mustJSON(t, map[string]any{"runId": id}))
	if err != nil {
		t.Fatal(err)
	}
	if rejected.(map[string]any)["record"].(domain.Record).Data["status"] != trainer.StatusRejected {
		t.Fatal("want rejected")
	}

	created, _ = svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.create", mustJSON(t, map[string]any{
		"type": "sft", "datasetId": "ds1", "recipe": map[string]any{"preset": "smoke"},
	}))
	id = created.(map[string]any)["record"].(domain.Record).ID
	cancelled, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.cancel", mustJSON(t, map[string]any{"runId": id}))
	if err != nil {
		t.Fatal(err)
	}
	if cancelled.(map[string]any)["record"].(domain.Record).Data["status"] != trainer.StatusCancelled {
		t.Fatal("want cancelled")
	}
}

func TestGPURunStaysPendingUntilApprove(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ds1", "createDataset": true, "jsonl": fourTypes,
	})); err != nil {
		t.Fatal(err)
	}
	created, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.create", mustJSON(t, map[string]any{
		"type": "sft", "datasetId": "ds1",
		"recipe": map[string]any{"baseModel": "Qwen/Qwen3-1.7B", "device": "cuda", "precision": "bf16", "maxSteps": 100},
	}))
	if err != nil {
		t.Fatal(err)
	}
	wrap := created.(map[string]any)
	rec := wrap["record"].(domain.Record)
	est := wrap["estimate"].(trainer.Estimate)
	if rec.Data["status"] != trainer.StatusPendingApproval {
		t.Fatalf("GPU run must not auto-queue, got %v", rec.Data["status"])
	}
	if !est.RequiresGPU || est.CostUSD <= 0 {
		t.Fatalf("GPU estimate must require spend: %+v", est)
	}
}

func TestEmbeddingRunApprovalAndPreviewMatch(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ret-ds", "createDataset": true, "jsonl": retrievalLine,
	})); err != nil {
		t.Fatal(err)
	}
	created, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.create", mustJSON(t, map[string]any{
		"type":      "embedding",
		"datasetId": "ret-ds",
		"recipe": map[string]any{
			"preset":         "smoke",
			"stub":           true,
			"maxSteps":       8,
			"matryoshkaDims": []int{32, 64},
			"queryPrefix":    "query: ",
			"passagePrefix":  "passage: ",
		},
	}))
	if err != nil {
		t.Fatal(err)
	}
	wrap := created.(map[string]any)
	rec := wrap["record"].(domain.Record)
	if rec.Data["type"] != trainer.RunEmbedding {
		t.Fatalf("type: %v", rec.Data["type"])
	}
	if rec.Data["status"] != trainer.StatusPendingApproval {
		t.Fatalf("embedding run must be pending_approval, got %v", rec.Data["status"])
	}
	est := wrap["estimate"].(trainer.Estimate)
	if est.RequiresGPU || est.CostUSD != 0 {
		t.Fatalf("CPU embedding smoke must be free: %+v", est)
	}
	raw, err := json.Marshal(rec.Data["recipe"])
	if err != nil {
		t.Fatal(err)
	}
	var stored trainer.Recipe
	if err := json.Unmarshal(raw, &stored); err != nil {
		t.Fatal(err)
	}
	if stored.Method != "mnrl" {
		t.Fatalf("method: %s", stored.Method)
	}
	if stored.MaxSteps != 8 {
		t.Fatalf("stored maxSteps 8, got %d", stored.MaxSteps)
	}
	if len(stored.MatryoshkaDims) != 2 || stored.MatryoshkaDims[0] != 32 {
		t.Fatalf("matryoshkaDims: %v", stored.MatryoshkaDims)
	}
	if stored.QueryPrefix != "query: " || stored.PassagePrefix != "passage: " {
		t.Fatalf("prefixes: %+v", stored)
	}
	if !stored.Normalize {
		t.Fatal("embedding smoke must normalize")
	}
	preview, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.preview", mustJSON(t, map[string]any{}))
	if err != nil {
		t.Fatal(err)
	}
	runs, _ := preview.(map[string]any)["runs"].([]map[string]any)
	if len(runs) != 1 {
		t.Fatalf("pending embedding runs: %d", len(runs))
	}
	if runs[0]["estimateCostUsd"] != rec.Data["estimateCostUsd"] {
		t.Fatalf("preview cost %v != stored %v", runs[0]["estimateCostUsd"], rec.Data["estimateCostUsd"])
	}
	if runs[0]["estimateSeconds"] != rec.Data["estimateSeconds"] {
		t.Fatalf("preview seconds %v != stored %v", runs[0]["estimateSeconds"], rec.Data["estimateSeconds"])
	}

	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.claim", mustJSON(t, map[string]any{
		"runId": rec.ID,
	})); err == nil {
		t.Fatal("claim before approve must fail")
	}
	approved, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.approve", mustJSON(t, map[string]any{
		"runId": rec.ID,
	}))
	if err != nil {
		t.Fatal(err)
	}
	rec = approved.(map[string]any)["record"].(domain.Record)
	if rec.Data["status"] != trainer.StatusQueued {
		t.Fatalf("after approve want queued, got %v", rec.Data["status"])
	}
	rec, token := claimWithLease(t, svc, admin, "worker-emb")
	if rec.Data["status"] != trainer.StatusRunning {
		t.Fatalf("claimed want running, got %v", rec.Data["status"])
	}
	reported, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.report", mustJSON(t, map[string]any{
		"runId":         rec.ID,
		"status":        "succeeded",
		"metrics":       map[string]any{"loss": 0.42, "eval_loss": 0.5},
		"artifactPath":  "artifacts/emb/adapter",
		"actualSeconds": 3,
		"workerId":      "worker-emb",
		"leaseToken":    token,
		"quant":         "bf16",
	}))
	if err != nil {
		t.Fatal(err)
	}
	rec = reported.(map[string]any)["record"].(domain.Record)
	if rec.Data["status"] != trainer.StatusSucceeded {
		t.Fatalf("report want succeeded, got %v", rec.Data["status"])
	}
	if rec.Data["outputModelId"] == nil || rec.Data["outputModelId"] == "" {
		t.Fatal("succeeded embedding run should register an output model")
	}
}

func TestEmbeddingRunRejectsUnknownTypeAndCancel(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ret-ds", "createDataset": true, "jsonl": retrievalLine,
	})); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.create", mustJSON(t, map[string]any{
		"type": "retrieval", "datasetId": "ret-ds", "recipe": map[string]any{"preset": "smoke", "stub": true},
	})); err == nil {
		t.Fatal("record type retrieval is not a run type")
	}
	created, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.create", mustJSON(t, map[string]any{
		"type": "embedding", "datasetId": "ret-ds", "recipe": map[string]any{"preset": "smoke", "stub": true},
	}))
	if err != nil {
		t.Fatal(err)
	}
	id := created.(map[string]any)["record"].(domain.Record).ID
	cancelled, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.cancel", mustJSON(t, map[string]any{"runId": id}))
	if err != nil {
		t.Fatal(err)
	}
	if cancelled.(map[string]any)["record"].(domain.Record).Data["status"] != trainer.StatusCancelled {
		t.Fatal("want cancelled")
	}
}

func TestManagedRunsRejectGenericCRUD(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	_, err := svc.CreateRecord(ctx, admin, testServerDataset, trainer.ColRuns, "", map[string]any{
		"type":          "sft",
		"baseModel":     "x",
		"datasetId":     "ds1",
		"recipe":        map[string]any{},
		"status":        trainer.StatusQueued,
		"approvalState": trainer.ApprovalApproved,
	})
	if err == nil {
		t.Fatal("generic create on managed runs collection must fail")
	}
}
