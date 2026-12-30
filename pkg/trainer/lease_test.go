package trainer_test

import (
	"context"
	"sync"
	"testing"
	"time"

	"github.com/fastygo/server/pkg/domain"
	"github.com/fastygo/server/pkg/service"
)

func queuedRun(t *testing.T, svc *service.CoreService, admin domain.Principal) string {
	t.Helper()
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ds1", "createDataset": true, "jsonl": fourTypes,
	})); err != nil {
		t.Fatal(err)
	}
	created, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.create", mustJSON(t, map[string]any{
		"type": "sft", "datasetId": "ds1", "recipe": map[string]any{"preset": "smoke", "stub": true},
	}))
	if err != nil {
		t.Fatal(err)
	}
	id := created.(map[string]any)["record"].(domain.Record).ID
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.approve", mustJSON(t, map[string]any{"runId": id})); err != nil {
		t.Fatal(err)
	}
	return id
}

func TestLeaseExclusiveClaim(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	_ = queuedRun(t, svc, admin)

	first, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.claim", mustJSON(t, map[string]any{"workerId": "w1"}))
	if err != nil {
		t.Fatal(err)
	}
	wrap := first.(map[string]any)
	if wrap["claimed"] != true {
		t.Fatal("first worker must claim")
	}
	rec := wrap["record"].(domain.Record)
	if rec.Data["leaseToken"] == nil || rec.Data["leaseToken"] == "" {
		t.Fatal("claimed run must carry a lease token")
	}

	second, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.claim", mustJSON(t, map[string]any{"workerId": "w2"}))
	if err != nil {
		t.Fatal(err)
	}
	if second.(map[string]any)["claimed"] != false {
		t.Fatalf("second worker must not steal a live lease: %+v", second)
	}

	token, _ := wrap["leaseToken"].(string)
	if token == "" {
		token, _ = rec.Data["leaseToken"].(string)
	}
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.report", mustJSON(t, map[string]any{
		"runId": rec.ID, "status": "succeeded", "workerId": "w2",
	})); err == nil {
		t.Fatal("report from a non-holder must fail")
	}
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.report", mustJSON(t, map[string]any{
		"runId": rec.ID, "status": "succeeded", "workerId": "w1",
	})); err == nil {
		t.Fatal("report without lease token must fail")
	}

	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.report", mustJSON(t, map[string]any{
		"runId": rec.ID, "status": "succeeded", "workerId": "w1", "leaseToken": token, "artifactPath": "x.gguf",
	})); err != nil {
		t.Fatal(err)
	}
}

func TestLeaseExpiredCanBeStolen(t *testing.T) {
	svc, mod, admin := setup(t)
	ctx := context.Background()
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	mod.SetClock(func() time.Time { return now })
	mod.SetLeaseTTL(time.Minute)
	_ = queuedRun(t, svc, admin)

	first, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.claim", mustJSON(t, map[string]any{"workerId": "w1"}))
	if err != nil {
		t.Fatal(err)
	}
	id := first.(map[string]any)["record"].(domain.Record).ID
	now = now.Add(2 * time.Minute)

	stolen, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.claim", mustJSON(t, map[string]any{"workerId": "w2"}))
	if err != nil {
		t.Fatal(err)
	}
	wrap := stolen.(map[string]any)
	if wrap["claimed"] != true {
		t.Fatal("expired lease must be stealable")
	}
	rec := wrap["record"].(domain.Record)
	if rec.ID != id {
		t.Fatalf("stole wrong run: %s vs %s", rec.ID, id)
	}
	if rec.Data["workerId"] != "w2" {
		t.Fatalf("workerId: %v", rec.Data["workerId"])
	}
}

func TestLeaseConcurrentClaimsOneWinner(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	_ = queuedRun(t, svc, admin)

	var wg sync.WaitGroup
	wins := make([]bool, 8)
	wg.Add(len(wins))
	for i := range wins {
		i := i
		go func() {
			defer wg.Done()
			out, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.claim", mustJSON(t, map[string]any{
				"workerId": "w-" + string(rune('a'+i)),
			}))
			if err != nil {
				return
			}
			if claimed, _ := out.(map[string]any)["claimed"].(bool); claimed {
				wins[i] = true
			}
		}()
	}
	wg.Wait()
	n := 0
	for _, w := range wins {
		if w {
			n++
		}
	}
	if n != 1 {
		t.Fatalf("want exactly one claim winner, got %d", n)
	}
}
