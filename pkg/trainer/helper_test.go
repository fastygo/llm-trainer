package trainer_test

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/schema"
	"github.com/fastygo/llm-trainer/pkg/trainer"
	"github.com/fastygo/server/pkg/domain"
	"github.com/fastygo/server/pkg/mount"
	"github.com/fastygo/server/pkg/service"
	"github.com/fastygo/server/pkg/store/memory"
)

const testServerDataset = "godudy"

func setup(t *testing.T) (*service.CoreService, *trainer.Module, domain.Principal) {
	t.Helper()
	ctx := context.Background()
	st := memory.NewStore()
	svc := service.NewCoreService(st, st, st, st, st)
	mod := trainer.NewModule(svc, nil)
	if err := svc.RegisterModule(mod); err != nil {
		t.Fatal(err)
	}
	admin := domain.OfflinePrincipal{}
	if _, err := svc.CreateDataset(ctx, admin, domain.Dataset{
		ID:          testServerDataset,
		Name:        "GoDudY",
		EntityModel: schema.EntityModel(),
	}); err != nil {
		t.Fatal(err)
	}
	if err := mount.MountModules(ctx, svc, map[string][]string{testServerDataset: {"trainer"}}); err != nil {
		t.Fatal(err)
	}
	svc.RequireMounts()
	mod.SetBundleRoot(t.TempDir())
	return svc, mod, admin
}

func seedArenaCases(t *testing.T, svc *service.CoreService, admin domain.Principal, suiteID string) {
	t.Helper()
	ctx := context.Background()
	if _, err := svc.CreateRecord(ctx, admin, testServerDataset, trainer.ColEvalSuites, suiteID, map[string]any{
		"name": suiteID, "status": "active",
	}); err != nil {
		t.Fatal(err)
	}
	for _, split := range []string{trainer.SplitHoldoutEval, trainer.SplitUnseen} {
		if _, err := svc.CreateRecord(ctx, admin, testServerDataset, trainer.ColEvalCases, "", map[string]any{
			"suiteId":  suiteID,
			"input":    "What is YSELF?",
			"expected": "A personal page.",
			"axis":     "clarity",
			"split":    split,
		}); err != nil {
			t.Fatal(err)
		}
	}
}

func claimWithLease(t *testing.T, svc *service.CoreService, admin domain.Principal, worker string) (domain.Record, string) {
	t.Helper()
	out, err := svc.ExecuteAction(context.Background(), admin, testServerDataset, "trainer.runs.claim", mustJSON(t, map[string]any{
		"workerId": worker,
	}))
	if err != nil {
		t.Fatal(err)
	}
	wrap := out.(map[string]any)
	if wrap["claimed"] != true {
		t.Fatalf("claim failed: %+v", wrap)
	}
	rec := wrap["record"].(domain.Record)
	token, _ := wrap["leaseToken"].(string)
	if token == "" {
		token, _ = rec.Data["leaseToken"].(string)
	}
	if token == "" {
		t.Fatal("claim must return leaseToken")
	}
	return rec, token
}

func mustJSON(t *testing.T, v any) json.RawMessage {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return b
}
