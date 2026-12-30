package trainer_test

import (
	"context"
	"strings"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/trainer"
	"github.com/fastygo/server/pkg/domain"
)

func TestHumanHoldoutPromotesAndRollback(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ds1", "createDataset": true, "jsonl": fourTypes,
	})); err != nil {
		t.Fatal(err)
	}
	a := succeedStubModel(t, svc, admin, "ds1", "model-a")
	b := succeedStubModel(t, svc, admin, "ds1", "model-b")

	suite, err := svc.CreateRecord(ctx, admin, testServerDataset, trainer.ColEvalSuites, "human-suite", map[string]any{
		"name": "human-suite", "status": "active",
	})
	if err != nil {
		t.Fatal(err)
	}
	holdout, err := svc.CreateRecord(ctx, admin, testServerDataset, trainer.ColEvalCases, "h1", map[string]any{
		"suiteId": suite.ID, "input": "q", "expected": "gold", "axis": "clarity", "split": trainer.SplitHoldoutEval,
	})
	if err != nil {
		t.Fatal(err)
	}
	unseen, err := svc.CreateRecord(ctx, admin, testServerDataset, trainer.ColEvalCases, "u1", map[string]any{
		"suiteId": suite.ID, "input": "q2", "expected": "gold", "axis": "clarity", "split": trainer.SplitUnseen,
	})
	if err != nil {
		t.Fatal(err)
	}

	queue, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.eval.reviewer_queue", mustJSON(t, map[string]any{
		"suiteId": suite.ID,
	}))
	if err != nil {
		t.Fatal(err)
	}
	if asIntTest(queue.(map[string]any)["count"]) != 1 {
		t.Fatalf("reviewer queue should list unlabeled holdout, got %+v", queue)
	}

	for _, id := range []string{holdout.ID, unseen.ID} {
		if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.eval.human_score", mustJSON(t, map[string]any{
			"caseId": id, "value": 0.9, "explanation": "pass",
		})); err != nil {
			t.Fatal(err)
		}
	}
	queue, err = svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.eval.reviewer_queue", mustJSON(t, map[string]any{
		"suiteId": suite.ID,
	}))
	if err != nil {
		t.Fatal(err)
	}
	if asIntTest(queue.(map[string]any)["count"]) != 0 {
		t.Fatalf("queue should be empty after labels, got %+v", queue)
	}

	arena, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.eval.arena", mustJSON(t, map[string]any{
		"suiteId": suite.ID, "modelId": a,
	}))
	if err != nil {
		t.Fatal(err)
	}
	if !arena.(map[string]any)["passed"].(bool) {
		t.Fatalf("human-labelled arena must pass: %+v", arena)
	}
	evalAndMergeAdapter(t, svc, admin, a, suite.ID)
	promoted, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.models.promote", mustJSON(t, map[string]any{
		"modelId": a,
	}))
	if err != nil {
		t.Fatal(err)
	}
	if promoted.(map[string]any)["record"].(domain.Record).Data["promoted"] != true {
		t.Fatal("want A promoted")
	}

	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.eval.arena", mustJSON(t, map[string]any{
		"suiteId": suite.ID, "modelId": b,
	})); err != nil {
		t.Fatal(err)
	}
	evalAndMergeAdapter(t, svc, admin, b, suite.ID)
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.models.promote", mustJSON(t, map[string]any{
		"modelId": b,
	})); err != nil {
		t.Fatal(err)
	}
	gotA, _ := svc.GetRecord(ctx, admin, testServerDataset, trainer.ColModels, a)
	if gotA.Data["promoted"] == true {
		t.Fatal("promoting B must demote A on the same channel")
	}
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.models.rollback", mustJSON(t, map[string]any{
		"modelId": a,
	})); err != nil {
		t.Fatal(err)
	}
	gotA, _ = svc.GetRecord(ctx, admin, testServerDataset, trainer.ColModels, a)
	gotB, _ := svc.GetRecord(ctx, admin, testServerDataset, trainer.ColModels, b)
	if gotA.Data["promoted"] != true {
		t.Fatal("rollback must restore A")
	}
	if gotB.Data["promoted"] == true {
		t.Fatal("rollback must demote B")
	}
}

func TestPairwiseIsBlind(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ds1", "createDataset": true, "jsonl": fourTypes,
	})); err != nil {
		t.Fatal(err)
	}
	a := succeedStubModel(t, svc, admin, "ds1", "pair-a")
	b := succeedStubModel(t, svc, admin, "ds1", "pair-b")
	suite, err := svc.CreateRecord(ctx, admin, testServerDataset, trainer.ColEvalSuites, "pair-suite", map[string]any{
		"name": "pair", "status": "active",
	})
	if err != nil {
		t.Fatal(err)
	}
	cas, err := svc.CreateRecord(ctx, admin, testServerDataset, trainer.ColEvalCases, "", map[string]any{
		"suiteId": suite.ID, "input": "q", "expected": "gold", "axis": "clarity", "split": trainer.SplitHoldoutEval,
	})
	if err != nil {
		t.Fatal(err)
	}
	pair, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.eval.pairwise", mustJSON(t, map[string]any{
		"caseId": cas.ID, "modelAId": a, "modelBId": b,
	}))
	if err != nil {
		t.Fatal(err)
	}
	raw := mustJSON(t, pair)
	if strings.Contains(string(raw), a) || strings.Contains(string(raw), b) {
		t.Fatalf("blind pair must not reveal model ids: %s", raw)
	}
	left := pair.(map[string]any)["left"].(map[string]any)
	right := pair.(map[string]any)["right"].(map[string]any)
	if left["output"] == nil || right["output"] == nil {
		t.Fatalf("pair missing outputs: %+v", pair)
	}
	pref, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.eval.pairwise", mustJSON(t, map[string]any{
		"caseId": cas.ID, "modelAId": a, "modelBId": b, "preference": "left",
	}))
	if err != nil {
		t.Fatal(err)
	}
	if pref.(map[string]any)["preference"] != "left" {
		t.Fatalf("preference: %+v", pref)
	}
}

func TestRAGCompareBeforeAfter(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ds1", "createDataset": true, "jsonl": fourTypes,
	})); err != nil {
		t.Fatal(err)
	}
	modelID := succeedStubModel(t, svc, admin, "ds1", "rag-m")
	suite, err := svc.CreateRecord(ctx, admin, testServerDataset, trainer.ColEvalSuites, "rag-suite", map[string]any{
		"name": "rag", "status": "active",
	})
	if err != nil {
		t.Fatal(err)
	}
	cas, err := svc.CreateRecord(ctx, admin, testServerDataset, trainer.ColEvalCases, "", map[string]any{
		"suiteId":  suite.ID,
		"input":    "What is YSELF?",
		"expected": "A personal page.",
		"axis":     "rag_faithfulness",
		"split":    trainer.SplitUnseen,
		"context":  []any{"Mine vs Everyone is the UX axis."},
	})
	if err != nil {
		t.Fatal(err)
	}
	out, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.eval.rag_compare", mustJSON(t, map[string]any{
		"caseId": cas.ID, "modelId": modelID,
	}))
	if err != nil {
		t.Fatal(err)
	}
	wrap := out.(map[string]any)
	without := wrap["withoutRAG"].(map[string]any)
	with := wrap["withRAG"].(map[string]any)
	if without["output"] == with["output"] {
		t.Fatal("RAG compare must generate different outputs with and without context")
	}
}

func TestEvalSuiteRequired(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ds1", "createDataset": true, "jsonl": fourTypes,
	})); err != nil {
		t.Fatal(err)
	}
	suite, err := svc.GetRecord(ctx, admin, testServerDataset, trainer.ColEvalSuites, "default-eval")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := svc.PatchRecord(ctx, admin, testServerDataset, trainer.ColEvalSuites, suite.ID, map[string]any{
		"status": "archived",
	}, suite.Version); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.create", mustJSON(t, map[string]any{
		"type": "sft", "datasetId": "ds1", "recipe": map[string]any{"preset": "smoke", "stub": true},
	})); err == nil {
		t.Fatal("create without an active eval suite must fail")
	}
}

func TestAgentCannotLowerPromoteThreshold(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ds1", "createDataset": true, "jsonl": fourTypes,
	})); err != nil {
		t.Fatal(err)
	}
	modelID := succeedStubModel(t, svc, admin, "ds1", "thr")
	seedArenaCases(t, svc, admin, "thr-suite")
	page, err := svc.QueryRecords(ctx, admin, testServerDataset, trainer.ColEvalCases, domain.Query{
		Filter: map[string]string{"suiteId": "thr-suite"},
		Limit:  10,
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, cas := range page.Records {
		if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.eval.human_score", mustJSON(t, map[string]any{
			"caseId": cas.ID, "value": 0.5,
		})); err != nil {
			t.Fatal(err)
		}
	}
	agent := domain.DefaultAgentPrincipal("mcp-agent")
	arena, err := svc.ExecuteAction(ctx, agent, testServerDataset, "trainer.eval.arena", mustJSON(t, map[string]any{
		"suiteId": "thr-suite", "modelId": modelID, "threshold": 0.1,
	}))
	if err != nil {
		t.Fatal(err)
	}
	wrap := arena.(map[string]any)
	if wrap["passed"].(bool) {
		t.Fatal("agent must not lower the promote threshold")
	}
	var threshold float64
	switch s := wrap["summary"].(type) {
	case trainer.ArenaSummary:
		threshold = s.Threshold
	case *trainer.ArenaSummary:
		threshold = s.Threshold
	case map[string]any:
		threshold, _ = s["threshold"].(float64)
	}
	if threshold != trainer.DefaultPromoteThreshold {
		t.Fatalf("threshold stayed %.2f, want default", threshold)
	}
}
