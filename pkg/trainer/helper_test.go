package trainer_test

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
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
	if _, err := svc.CreateRecord(ctx, admin, testServerDataset, trainer.ColEvalSuites, "default-eval", map[string]any{
		"name": "default-eval", "status": "active",
	}); err != nil {
		t.Fatal(err)
	}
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

func seedPassingHoldout(t *testing.T, svc *service.CoreService, admin domain.Principal, suiteID string) {
	t.Helper()
	ctx := context.Background()
	seedArenaCases(t, svc, admin, suiteID)
	page, err := svc.QueryRecords(ctx, admin, testServerDataset, trainer.ColEvalCases, domain.Query{
		Filter: map[string]string{"suiteId": suiteID},
		Limit:  20,
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, cas := range page.Records {
		if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.eval.human_score", mustJSON(t, map[string]any{
			"caseId": cas.ID, "value": 0.9, "explanation": "pass",
		})); err != nil {
			t.Fatal(err)
		}
	}
}

func evalAndMergeAdapter(t *testing.T, svc *service.CoreService, admin domain.Principal, modelID, suiteID string) {
	t.Helper()
	ctx := context.Background()
	model, err := svc.GetRecord(ctx, admin, testServerDataset, trainer.ColModels, modelID)
	if err != nil {
		t.Fatal(err)
	}
	adapterID, _ := model.Data["adapterId"].(string)
	if adapterID == "" {
		t.Fatal("missing adapterId")
	}
	eval, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.adapters.eval", mustJSON(t, map[string]any{
		"adapterId": adapterID, "suiteId": suiteID,
	}))
	if err != nil {
		t.Fatal(err)
	}
	if eval.(map[string]any)["passed"] != true {
		t.Fatalf("adapter eval must pass: %+v", eval)
	}
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.adapters.merge", mustJSON(t, map[string]any{
		"adapterId": adapterID,
	})); err != nil {
		t.Fatal(err)
	}
}

func succeedStubModel(t *testing.T, svc *service.CoreService, admin domain.Principal, datasetID, name string) string {
	t.Helper()
	ctx := context.Background()
	created, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.create", mustJSON(t, map[string]any{
		"name": name, "type": "sft", "datasetId": datasetID, "recipe": map[string]any{"preset": "smoke", "stub": true},
	}))
	if err != nil {
		t.Fatal(err)
	}
	runID := created.(map[string]any)["record"].(domain.Record).ID
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.approve", mustJSON(t, map[string]any{"runId": runID})); err != nil {
		t.Fatal(err)
	}
	worker := "w-" + name
	rec, token := claimWithLease(t, svc, admin, worker)
	reported, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.report", mustJSON(t, map[string]any{
		"runId": rec.ID, "status": "succeeded", "workerId": worker, "leaseToken": token,
		"artifactPath": "artifacts/" + name + ".gguf", "adapterPath": "artifacts/" + name + "-adapter",
	}))
	if err != nil {
		t.Fatal(err)
	}
	id, _ := reported.(map[string]any)["record"].(domain.Record).Data["outputModelId"].(string)
	if id == "" {
		t.Fatal("missing outputModelId")
	}
	return id
}

func succeedEmbeddingStub(t *testing.T, svc *service.CoreService, admin domain.Principal, datasetID, name string) string {
	t.Helper()
	id, _ := succeedEmbeddingModel(t, svc, admin, datasetID, name, true, nil)
	return id
}

func succeedEmbeddingModel(t *testing.T, svc *service.CoreService, admin domain.Principal, datasetID, name string, stub bool, extra map[string]any) (string, string) {
	t.Helper()
	ctx := context.Background()
	recipe := map[string]any{"preset": "smoke", "method": "mnrl", "stub": stub, "baseModel": "sentence-transformers/all-MiniLM-L6-v2"}
	for k, v := range extra {
		recipe[k] = v
	}
	created, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.create", mustJSON(t, map[string]any{
		"name": name, "type": "embedding", "datasetId": datasetID, "recipe": recipe,
	}))
	if err != nil {
		t.Fatal(err)
	}
	runID := created.(map[string]any)["record"].(domain.Record).ID
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.approve", mustJSON(t, map[string]any{"runId": runID})); err != nil {
		t.Fatal(err)
	}
	worker := "w-" + name
	rec, token := claimWithLease(t, svc, admin, worker)
	adapter := filepath.Join(t.TempDir(), name+"-adapter")
	if err := os.MkdirAll(adapter, 0o755); err != nil {
		t.Fatal(err)
	}
	art := filepath.Join(adapter, "model.gguf")
	if err := os.WriteFile(art, append([]byte("GGUF\x00stub-"), []byte(name)...), 0o644); err != nil {
		t.Fatal(err)
	}
	reported, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.report", mustJSON(t, map[string]any{
		"runId": rec.ID, "status": "succeeded", "workerId": worker, "leaseToken": token,
		"artifactPath": art, "adapterPath": adapter, "quant": "gguf_q8_0",
	}))
	if err != nil {
		t.Fatal(err)
	}
	id, _ := reported.(map[string]any)["record"].(domain.Record).Data["outputModelId"].(string)
	if id == "" {
		t.Fatal("missing outputModelId")
	}
	return id, adapter
}

func asIntTest(v any) int {
	switch n := v.(type) {
	case int:
		return n
	case int64:
		return int(n)
	case float64:
		return int(n)
	default:
		return 0
	}
}

func mustJSON(t *testing.T, v any) json.RawMessage {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return b
}
