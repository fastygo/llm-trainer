package trainer_test

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/trainer"
	"github.com/fastygo/server/pkg/domain"
	"github.com/fastygo/server/pkg/service"
)

func sftJSONL(id, assistant, status string) string {
	return fmt.Sprintf(`{"id":%q,"contract":"llm-trainer/v1","type":"sft","messages":[{"role":"user","content":"What is YSELF?"},{"role":"assistant","content":%q,"generator":"Qwen/Qwen3-1.7B"}],"provenance":{"turns":[{"message_index":1,"target":"messages","model":"Qwen/Qwen3-1.7B","provider":"local","license":"Apache-2.0","training_allowed":true}]},"consent":{"purposes":["llm_training"]},"anonymization":{"status":"redacted"},"review":{"status":%q},"split":"train"}`, id, assistant, status)
}

func reviewBatchJSONL() string {
	var b strings.Builder
	for i := 0; i < 10; i++ {
		b.WriteString(sftJSONL(fmt.Sprintf("g%02d", i), "A personal page, not a social network.", "pending"))
		b.WriteByte('\n')
	}
	b.WriteString(sftJSONL("short1", "short ok!!!", "pending"))
	b.WriteByte('\n')
	b.WriteString(sftJSONL("tiny1", "no", "pending"))
	b.WriteByte('\n')
	return b.String()
}

func TestBatchesCreateScoresAndSamples(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	out, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.batches.create", mustJSON(t, map[string]any{
		"datasetId": "ds-batch", "createDataset": true, "jsonl": reviewBatchJSONL(), "seed": 1,
	}))
	if err != nil {
		t.Fatal(err)
	}
	wrap := out.(map[string]any)
	if asIntTest(wrap["passed"]) != 10 {
		t.Fatalf("passed: %+v", wrap)
	}
	if asIntTest(wrap["autoRejected"]) != 1 {
		t.Fatalf("autoRejected: %+v", wrap)
	}
	if asIntTest(wrap["disputed"]) != 1 {
		t.Fatalf("disputed: %+v", wrap)
	}
	if asIntTest(wrap["sampled"]) != 2 {
		t.Fatalf("sample must be 10%% of passed plus all disputed, got %+v", wrap)
	}
	batchID := asStringTest(wrap["batchId"])
	q, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.batches.queue", mustJSON(t, map[string]any{
		"batchId": batchID,
	}))
	if err != nil {
		t.Fatal(err)
	}
	queue := q.(map[string]any)
	if asIntTest(queue["count"]) != 2 {
		t.Fatalf("queue: %+v", queue)
	}
}

func TestImportPendingExcludedFromVersion(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	out, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ds-pend", "createDataset": true, "jsonl": sftJSONL("p1", "A personal page, not a social network.", "pending"),
	}))
	if err != nil {
		t.Fatal(err)
	}
	rep := out.(trainer.ImportReport)
	if rep.Accepted != 1 {
		t.Fatalf("accepted: %+v", rep)
	}
	if rep.VersionID != "" {
		t.Fatalf("pending items must not publish a train version: %+v", rep)
	}
}

func TestBatchesAcceptOwnerOnlyAndPublishesApproved(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	created, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.batches.create", mustJSON(t, map[string]any{
		"datasetId": "ds-batch", "createDataset": true, "jsonl": reviewBatchJSONL(), "seed": 1,
	}))
	if err != nil {
		t.Fatal(err)
	}
	wrap := created.(map[string]any)
	batchID := asStringTest(wrap["batchId"])
	queue := mustBatchQueue(t, svc, admin, batchID)

	agent := domain.DefaultAgentPrincipal("mcp-agent")
	_, err = svc.ExecuteAction(ctx, agent, testServerDataset, "trainer.batches.accept", mustJSON(t, map[string]any{
		"batchId": batchID,
	}))
	if err == nil {
		t.Fatal("agent must not accept a batch")
	}
	if !errors.Is(err, domain.ErrForbidden) {
		t.Fatalf("want forbidden, got %v", err)
	}

	for _, row := range queue {
		if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.batches.review", mustJSON(t, map[string]any{
			"batchId": batchID, "itemId": asStringTest(row["itemId"]), "verdict": "accept",
		})); err != nil {
			t.Fatal(err)
		}
	}
	acc, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.batches.accept", mustJSON(t, map[string]any{
		"batchId": batchID,
	}))
	if err != nil {
		t.Fatal(err)
	}
	got := acc.(map[string]any)
	if asStringTest(got["versionId"]) == "" {
		t.Fatalf("accept must publish a version: %+v", got)
	}
	if asIntTest(got["approved"]) != 11 {
		t.Fatalf("10 passed + 1 disputed accepted, not the auto-reject: %+v", got)
	}
	batch, err := svc.GetRecord(ctx, admin, testServerDataset, trainer.ColReviewBatches, batchID)
	if err != nil {
		t.Fatal(err)
	}
	if batch.Data["status"] != trainer.BatchAccepted {
		t.Fatalf("status: %v", batch.Data["status"])
	}

	cal, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.batches.calibration", mustJSON(t, map[string]any{
		"batchId": batchID,
	}))
	if err != nil {
		t.Fatal(err)
	}
	if asIntTest(cal.(map[string]any)["n"]) != 2 {
		t.Fatalf("calibration: %+v", cal)
	}
}

func TestBatchesAcceptFailsOnSampleErrorRate(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	created, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.batches.create", mustJSON(t, map[string]any{
		"datasetId": "ds-batch", "createDataset": true, "jsonl": reviewBatchJSONL(), "seed": 1,
	}))
	if err != nil {
		t.Fatal(err)
	}
	batchID := asStringTest(created.(map[string]any)["batchId"])
	queue := mustBatchQueue(t, svc, admin, batchID)
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.batches.review", mustJSON(t, map[string]any{
		"batchId": batchID, "itemId": asStringTest(queue[0]["itemId"]), "verdict": "reject",
	})); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.batches.review", mustJSON(t, map[string]any{
		"batchId": batchID, "itemId": asStringTest(queue[1]["itemId"]), "verdict": "accept",
	})); err != nil {
		t.Fatal(err)
	}
	_, err = svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.batches.accept", mustJSON(t, map[string]any{
		"batchId": batchID,
	}))
	if err == nil {
		t.Fatal("50% sample error must fail the batch")
	}
	batch, err := svc.GetRecord(ctx, admin, testServerDataset, trainer.ColReviewBatches, batchID)
	if err != nil {
		t.Fatal(err)
	}
	if batch.Data["status"] != trainer.BatchNeedsRework {
		t.Fatalf("want needs_rework, got %v", batch.Data["status"])
	}
}

func TestManagedReviewBatchesRejectGenericCRUD(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	_, err := svc.CreateRecord(ctx, admin, testServerDataset, trainer.ColReviewBatches, "", map[string]any{
		"name": "bootleg", "status": trainer.BatchPendingReview, "datasetId": "ds1",
	})
	if err == nil {
		t.Fatal("generic create on managed review_batches must fail")
	}
}

func TestBatchesReturnOwnerOnly(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	created, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.batches.create", mustJSON(t, map[string]any{
		"datasetId": "ds-batch", "createDataset": true, "jsonl": reviewBatchJSONL(), "seed": 1,
	}))
	if err != nil {
		t.Fatal(err)
	}
	batchID := asStringTest(created.(map[string]any)["batchId"])
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.batches.return", mustJSON(t, map[string]any{
		"batchId": batchID,
	})); err != nil {
		t.Fatal(err)
	}
	batch, err := svc.GetRecord(ctx, admin, testServerDataset, trainer.ColReviewBatches, batchID)
	if err != nil {
		t.Fatal(err)
	}
	if batch.Data["status"] != trainer.BatchNeedsRework {
		t.Fatalf("status: %v", batch.Data["status"])
	}
}

func mustBatchQueue(t *testing.T, svc *service.CoreService, admin domain.Principal, batchID string) []map[string]any {
	t.Helper()
	q, err := svc.ExecuteAction(context.Background(), admin, testServerDataset, "trainer.batches.queue", mustJSON(t, map[string]any{
		"batchId": batchID,
	}))
	if err != nil {
		t.Fatal(err)
	}
	pending, _ := q.(map[string]any)["pending"].([]map[string]any)
	if pending == nil {
		raw, _ := q.(map[string]any)["pending"].([]any)
		for _, x := range raw {
			if m, ok := x.(map[string]any); ok {
				pending = append(pending, m)
			}
		}
	}
	if len(pending) == 0 {
		t.Fatalf("empty queue: %+v", q)
	}
	return pending
}
