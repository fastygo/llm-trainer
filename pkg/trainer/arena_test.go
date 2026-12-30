package trainer_test

import (
	"context"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/trainer"
	"github.com/fastygo/server/pkg/domain"
)

func TestArenaPassAndFailPromote(t *testing.T) {
	svc, _, admin := setup(t)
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
	runID := created.(map[string]any)["record"].(domain.Record).ID
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.approve", mustJSON(t, map[string]any{"runId": runID})); err != nil {
		t.Fatal(err)
	}
	claimed, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.claim", mustJSON(t, map[string]any{"workerId": "w1"}))
	if err != nil {
		t.Fatal(err)
	}
	rec := claimed.(map[string]any)["record"].(domain.Record)
	reported, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.report", mustJSON(t, map[string]any{
		"runId": rec.ID, "status": "succeeded", "workerId": "w1", "artifactPath": "a.gguf",
	}))
	if err != nil {
		t.Fatal(err)
	}
	modelID := reported.(map[string]any)["record"].(domain.Record).Data["outputModelId"].(string)

	suite, err := svc.CreateRecord(ctx, admin, testServerDataset, trainer.ColEvalSuites, "", map[string]any{
		"name": "arena", "status": "active",
	})
	if err != nil {
		t.Fatal(err)
	}
	holdout, err := svc.CreateRecord(ctx, admin, testServerDataset, trainer.ColEvalCases, "", map[string]any{
		"suiteId": suite.ID, "input": "q", "expected": "gold", "axis": "clarity", "split": trainer.SplitHoldoutEval,
	})
	if err != nil {
		t.Fatal(err)
	}
	unseen, err := svc.CreateRecord(ctx, admin, testServerDataset, trainer.ColEvalCases, "", map[string]any{
		"suiteId": suite.ID, "input": "q2", "expected": "gold", "axis": "clarity", "split": trainer.SplitUnseen,
	})
	if err != nil {
		t.Fatal(err)
	}

	fail, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.eval.arena", mustJSON(t, map[string]any{
		"suiteId": suite.ID, "modelId": modelID,
		"outputs":      map[string]string{holdout.ID: "", unseen.ID: ""},
		"createScores": true,
	}))
	if err != nil {
		t.Fatal(err)
	}
	if fail.(map[string]any)["passed"].(bool) {
		t.Fatal("empty outputs must fail the arena")
	}
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.models.promote", mustJSON(t, map[string]any{
		"modelId": modelID,
	})); err == nil {
		t.Fatal("promote after a failing arena must be rejected")
	}

	pass, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.eval.arena", mustJSON(t, map[string]any{
		"suiteId": suite.ID, "modelId": modelID,
	}))
	if err != nil {
		t.Fatal(err)
	}
	if !pass.(map[string]any)["passed"].(bool) {
		t.Fatalf("expected-as-output stub scores should pass: %+v", pass)
	}
	promoted, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.models.promote", mustJSON(t, map[string]any{
		"modelId": modelID,
	}))
	if err != nil {
		t.Fatal(err)
	}
	if promoted.(map[string]any)["record"].(domain.Record).Data["promoted"] != true {
		t.Fatal("want promoted")
	}
}
