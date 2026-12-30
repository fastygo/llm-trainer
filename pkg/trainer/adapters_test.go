package trainer_test

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/trainer"
	"github.com/fastygo/server/pkg/domain"
)

func TestSFTReportCreatesUnmergedAdapter(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ds1", "createDataset": true, "jsonl": fourTypes,
	})); err != nil {
		t.Fatal(err)
	}
	modelID := succeedStubModel(t, svc, admin, "ds1", "adapter-sft")
	model, err := svc.GetRecord(ctx, admin, testServerDataset, trainer.ColModels, modelID)
	if err != nil {
		t.Fatal(err)
	}
	if model.Data["merged"] == true {
		t.Fatal("generation report must leave the model unmerged")
	}
	adapterID := asStringTest(model.Data["adapterId"])
	if adapterID == "" {
		t.Fatal("generation report must create an adapter")
	}
	adapter, err := svc.GetRecord(ctx, admin, testServerDataset, trainer.ColAdapters, adapterID)
	if err != nil {
		t.Fatal(err)
	}
	if asIntTest(adapter.Data["version"]) != 1 {
		t.Fatalf("first adapter version: %v", adapter.Data["version"])
	}
	if adapter.Data["status"] != trainer.AdapterStatusReady {
		t.Fatalf("status: %v", adapter.Data["status"])
	}
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.models.promote", mustJSON(t, map[string]any{
		"modelId": modelID,
	})); err == nil {
		t.Fatal("promote of an unmerged generation model must fail")
	} else if !strings.Contains(err.Error(), "merged") {
		t.Fatalf("want merged refusal, got %v", err)
	}
}

func TestAdaptersEvalMergeThenPromote(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ds1", "createDataset": true, "jsonl": fourTypes,
	})); err != nil {
		t.Fatal(err)
	}
	modelID := succeedStubModel(t, svc, admin, "ds1", "promotable")
	seedPassingHoldout(t, svc, admin, "adapter-holdout")
	evalAndMergeAdapter(t, svc, admin, modelID, "adapter-holdout")
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.models.promote", mustJSON(t, map[string]any{
		"modelId": modelID,
	})); err != nil {
		t.Fatalf("promote after eval+merge: %v", err)
	}
	got, err := svc.GetRecord(ctx, admin, testServerDataset, trainer.ColModels, modelID)
	if err != nil {
		t.Fatal(err)
	}
	if got.Data["promoted"] != true {
		t.Fatal("model should be promoted")
	}
	if got.Data["merged"] != true || got.Data["quant"] != "gguf_q8_0" {
		t.Fatalf("promoted generation model must be merged Q8_0: %+v", got.Data)
	}
}

func TestAdaptersMergeRefusesFailedEval(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ds1", "createDataset": true, "jsonl": fourTypes,
	})); err != nil {
		t.Fatal(err)
	}
	modelID := succeedStubModel(t, svc, admin, "ds1", "fail-eval")
	model, _ := svc.GetRecord(ctx, admin, testServerDataset, trainer.ColModels, modelID)
	adapterID := asStringTest(model.Data["adapterId"])
	seedArenaCases(t, svc, admin, "fail-suite")
	eval, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.adapters.eval", mustJSON(t, map[string]any{
		"adapterId": adapterID, "suiteId": "fail-suite",
	}))
	if err != nil {
		t.Fatal(err)
	}
	if eval.(map[string]any)["passed"] == true {
		t.Fatal("stub judge without human holdout must fail adapter eval")
	}
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.adapters.merge", mustJSON(t, map[string]any{
		"adapterId": adapterID,
	})); err == nil {
		t.Fatal("merge after failed eval must be refused")
	}
}

func TestAdaptersMergeOwnerOnly(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ds1", "createDataset": true, "jsonl": fourTypes,
	})); err != nil {
		t.Fatal(err)
	}
	modelID := succeedStubModel(t, svc, admin, "ds1", "owner-merge")
	model, _ := svc.GetRecord(ctx, admin, testServerDataset, trainer.ColModels, modelID)
	adapterID := asStringTest(model.Data["adapterId"])
	agent := domain.DefaultAgentPrincipal("mcp-agent")
	_, err := svc.ExecuteAction(ctx, agent, testServerDataset, "trainer.adapters.merge", mustJSON(t, map[string]any{
		"adapterId": adapterID,
	}))
	if err == nil {
		t.Fatal("agent must not merge")
	}
	if !errors.Is(err, domain.ErrForbidden) {
		t.Fatalf("want forbidden, got %v", err)
	}
}

func TestAdaptersContinueVersionsAndCompare(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ds1", "createDataset": true, "jsonl": fourTypes,
	})); err != nil {
		t.Fatal(err)
	}
	v1ID := succeedStubModel(t, svc, admin, "ds1", "v1")
	v1, _ := svc.GetRecord(ctx, admin, testServerDataset, trainer.ColModels, v1ID)
	parentID := asStringTest(v1.Data["adapterId"])
	cont, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.adapters.continue", mustJSON(t, map[string]any{
		"adapterId": parentID, "type": "dpo", "name": "v2-dpo",
	}))
	if err != nil {
		t.Fatal(err)
	}
	run := cont.(map[string]any)["record"].(domain.Record)
	if run.Data["status"] != trainer.StatusPendingApproval {
		t.Fatalf("continue must create pending_approval, got %v", run.Data["status"])
	}
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.approve", mustJSON(t, map[string]any{
		"runId": run.ID,
	})); err != nil {
		t.Fatal(err)
	}
	rec, token := claimWithLease(t, svc, admin, "w-v2")
	reported, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.report", mustJSON(t, map[string]any{
		"runId": rec.ID, "status": "succeeded", "workerId": "w-v2", "leaseToken": token,
		"adapterPath": "artifacts/v2-adapter", "artifactPath": "artifacts/v2.gguf",
	}))
	if err != nil {
		t.Fatal(err)
	}
	childModelID := asStringTest(reported.(map[string]any)["record"].(domain.Record).Data["outputModelId"])
	child, err := svc.GetRecord(ctx, admin, testServerDataset, trainer.ColModels, childModelID)
	if err != nil {
		t.Fatal(err)
	}
	childAdapterID := asStringTest(child.Data["adapterId"])
	childAdapter, err := svc.GetRecord(ctx, admin, testServerDataset, trainer.ColAdapters, childAdapterID)
	if err != nil {
		t.Fatal(err)
	}
	if asIntTest(childAdapter.Data["version"]) != 2 {
		t.Fatalf("continued adapter version: %v", childAdapter.Data["version"])
	}
	if asStringTest(childAdapter.Data["parentAdapterId"]) != parentID {
		t.Fatalf("parentAdapterId: %v", childAdapter.Data["parentAdapterId"])
	}
	cmp, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.adapters.compare", mustJSON(t, map[string]any{
		"leftAdapterId": parentID, "rightAdapterId": childAdapterID,
	}))
	if err != nil {
		t.Fatal(err)
	}
	wrap := cmp.(map[string]any)
	if wrap["left"] == nil || wrap["right"] == nil {
		t.Fatalf("compare payload: %+v", wrap)
	}
}

func TestRunsCreateRejectsMergeType(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ds1", "createDataset": true, "jsonl": fourTypes,
	})); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.create", mustJSON(t, map[string]any{
		"type": "merge", "datasetId": "ds1", "recipe": map[string]any{"preset": "smoke", "stub": true},
	})); err == nil {
		t.Fatal("runs.create must not accept type merge")
	}
}

func TestManagedAdaptersRejectGenericCRUD(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	_, err := svc.CreateRecord(ctx, admin, testServerDataset, trainer.ColAdapters, "", map[string]any{
		"name": "bootleg", "version": 1, "baseModel": "x", "status": trainer.AdapterStatusReady,
	})
	if err == nil {
		t.Fatal("generic create on managed adapters collection must fail")
	}
}

func TestEmbeddingReportStaysMergedWithoutAdapter(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ret-ds", "createDataset": true, "jsonl": retrievalLine,
	})); err != nil {
		t.Fatal(err)
	}
	modelID := succeedEmbeddingStub(t, svc, admin, "ret-ds", "emb-merged")
	model, err := svc.GetRecord(ctx, admin, testServerDataset, trainer.ColModels, modelID)
	if err != nil {
		t.Fatal(err)
	}
	if model.Data["merged"] != true {
		t.Fatal("embedding report must stay merged Q8_0")
	}
	if asStringTest(model.Data["adapterId"]) != "" {
		t.Fatal("embedding runs must not create a LoRA adapter record")
	}
}
