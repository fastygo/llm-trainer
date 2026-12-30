package trainer_test

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/trainer"
	"github.com/fastygo/server/pkg/domain"
	"github.com/fastygo/server/pkg/service"
)

func TestSweepCreateLeavesTrialsPending(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ds1", "createDataset": true, "jsonl": fourTypes,
	})); err != nil {
		t.Fatal(err)
	}
	out, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.sweeps.create", mustJSON(t, map[string]any{
		"datasetId":     "ds1",
		"type":          "sft",
		"ranks":         []int{4, 8},
		"learningRates": []float64{1e-4, 2e-4},
		"recipe":        map[string]any{"preset": "smoke", "stub": true},
	}))
	if err != nil {
		t.Fatal(err)
	}
	wrap := out.(map[string]any)
	if asIntTest(wrap["trials"]) != 4 {
		t.Fatalf("want 4 trials, got %+v", wrap)
	}
	sweep := wrap["record"].(domain.Record)
	if sweep.Data["status"] != trainer.SweepStatusPending {
		t.Fatalf("sweep status: %v", sweep.Data["status"])
	}
	for _, id := range stringSliceTest(wrap["runIds"]) {
		rec, err := svc.GetRecord(ctx, admin, testServerDataset, trainer.ColRuns, id)
		if err != nil {
			t.Fatal(err)
		}
		if rec.Data["status"] != trainer.StatusPendingApproval {
			t.Fatalf("trial %s must stay pending_approval, got %v", id, rec.Data["status"])
		}
		if asStringTest(rec.Data["sweepId"]) != sweep.ID {
			t.Fatalf("sweepId: %v", rec.Data["sweepId"])
		}
	}
}

func TestSweepRefusesUnboundedGrid(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ds1", "createDataset": true, "jsonl": fourTypes,
	})); err != nil {
		t.Fatal(err)
	}
	_, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.sweeps.create", mustJSON(t, map[string]any{
		"datasetId":     "ds1",
		"ranks":         []int{4, 8, 16, 32},
		"learningRates": []float64{5e-5, 1e-4, 2e-4, 3e-4},
		"recipe":        map[string]any{"preset": "smoke", "stub": true},
	}))
	if err == nil {
		t.Fatal("16-cell grid must be refused")
	}
	if !strings.Contains(err.Error(), "at most") {
		t.Fatalf("want bounded-grid error, got %v", err)
	}
}

func TestSweepApproveOwnerOnlyThenCompare(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ds1", "createDataset": true, "jsonl": fourTypes,
	})); err != nil {
		t.Fatal(err)
	}
	created, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.sweeps.create", mustJSON(t, map[string]any{
		"datasetId":     "ds1",
		"ranks":         []int{4, 8},
		"learningRates": []float64{1e-4, 2e-4},
		"recipe":        map[string]any{"preset": "smoke", "stub": true},
	}))
	if err != nil {
		t.Fatal(err)
	}
	wrap := created.(map[string]any)
	sweepID := wrap["record"].(domain.Record).ID
	runIDs := stringSliceTest(wrap["runIds"])

	agent := domain.DefaultAgentPrincipal("mcp-agent")
	_, err = svc.ExecuteAction(ctx, agent, testServerDataset, "trainer.sweeps.approve", mustJSON(t, map[string]any{
		"sweepId": sweepID,
	}))
	if err == nil {
		t.Fatal("agent must not approve a sweep")
	}
	if !errors.Is(err, domain.ErrForbidden) {
		t.Fatalf("want forbidden, got %v", err)
	}

	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.sweeps.approve", mustJSON(t, map[string]any{
		"sweepId": sweepID,
	})); err != nil {
		t.Fatal(err)
	}

	losses := []map[string]any{
		{"loss": 0.40, "eval_loss": 0.42},
		{"loss": 0.30, "eval_loss": 0.28}, // winner
		{"loss": 0.20, "eval_loss": 0.55}, // overfit
		{"loss": 0.35, "eval_loss": 0.36},
	}
	for i, id := range runIDs {
		reportSweepTrial(t, svc, admin, id, "w-sw-"+id[:8], losses[i])
	}

	cmp, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.sweeps.compare", mustJSON(t, map[string]any{
		"sweepId": sweepID,
	}))
	if err != nil {
		t.Fatal(err)
	}
	summary := cmp.(map[string]any)
	if asStringTest(summary["winnerRunId"]) != runIDs[1] {
		t.Fatalf("winner should be lowest val loss without overfit, got %+v", summary)
	}
	trials := summary["trials"].([]map[string]any)
	overfitN := 0
	for _, row := range trials {
		if row["overfit"] == true {
			overfitN++
		}
	}
	if overfitN != 1 {
		t.Fatalf("want 1 overfit trial, got %+v", trials)
	}
	sweep, err := svc.GetRecord(ctx, admin, testServerDataset, trainer.ColSweeps, sweepID)
	if err != nil {
		t.Fatal(err)
	}
	if sweep.Data["status"] != trainer.SweepStatusComplete {
		t.Fatalf("sweep status after compare: %v", sweep.Data["status"])
	}
}

func TestManagedSweepsRejectGenericCRUD(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	_, err := svc.CreateRecord(ctx, admin, testServerDataset, trainer.ColSweeps, "", map[string]any{
		"name": "bootleg", "status": trainer.SweepStatusPending, "datasetId": "ds1",
	})
	if err == nil {
		t.Fatal("generic create on managed sweeps collection must fail")
	}
}

func TestSweepSmokeDefaultIsSingleCell(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ds1", "createDataset": true, "jsonl": fourTypes,
	})); err != nil {
		t.Fatal(err)
	}
	out, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.sweeps.create", mustJSON(t, map[string]any{
		"datasetId": "ds1",
		"recipe":    map[string]any{"preset": "smoke", "stub": true},
	}))
	if err != nil {
		t.Fatal(err)
	}
	if asIntTest(out.(map[string]any)["trials"]) != 1 {
		t.Fatalf("smoke default grid should be 1 cell: %+v", out)
	}
}

func reportSweepTrial(t *testing.T, svc *service.CoreService, admin domain.Principal, runID, worker string, metrics map[string]any) {
	t.Helper()
	ctx := context.Background()
	claimed, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.claim", mustJSON(t, map[string]any{
		"workerId": worker, "runId": runID,
	}))
	if err != nil {
		t.Fatal(err)
	}
	wrap := claimed.(map[string]any)
	if wrap["claimed"] != true {
		t.Fatalf("claim %s: %+v", runID, wrap)
	}
	rec := wrap["record"].(domain.Record)
	token, _ := wrap["leaseToken"].(string)
	if token == "" {
		token, _ = rec.Data["leaseToken"].(string)
	}
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.report", mustJSON(t, map[string]any{
		"runId": runID, "status": "succeeded", "workerId": worker, "leaseToken": token,
		"adapterPath": "artifacts/" + runID + "-adapter", "artifactPath": "artifacts/" + runID + ".gguf",
		"metrics": metrics,
	})); err != nil {
		t.Fatal(err)
	}
}

func stringSliceTest(v any) []string {
	switch t := v.(type) {
	case []string:
		return t
	case []any:
		out := make([]string, 0, len(t))
		for _, x := range t {
			if s, ok := x.(string); ok {
				out = append(out, s)
			}
		}
		return out
	default:
		return nil
	}
}
