package trainer_test

import (
	"context"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/judge"
	"github.com/fastygo/llm-trainer/pkg/trainer"
)

func TestEvalScoreUsesStubJudge(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()

	suite, err := svc.CreateRecord(ctx, admin, testServerDataset, trainer.ColEvalSuites, "", map[string]any{
		"name": "holdout-v0", "status": "active",
	})
	if err != nil {
		t.Fatal(err)
	}
	cas, err := svc.CreateRecord(ctx, admin, testServerDataset, trainer.ColEvalCases, "", map[string]any{
		"suiteId":  suite.ID,
		"input":    "What is YSELF?",
		"expected": "A personal page.",
		"axis":     judge.AxisClarity,
	})
	if err != nil {
		t.Fatal(err)
	}
	exp, err := svc.CreateRecord(ctx, admin, testServerDataset, trainer.ColExperiments, "", map[string]any{
		"name": "stub-exp", "suiteId": suite.ID, "status": "running",
	})
	if err != nil {
		t.Fatal(err)
	}

	out, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.eval.score", mustJSON(t, map[string]any{
		"experimentId": exp.ID,
		"caseId":       cas.ID,
		"output":       "short",
		"createScore":  true,
	}))
	if err != nil {
		t.Fatal(err)
	}
	wrap := out.(map[string]any)
	sc := wrap["score"].(judge.Score)
	if sc.Judge != judge.StubName {
		t.Fatalf("want stub judge, got %s", sc.Judge)
	}
	if sc.Value <= 0 {
		t.Fatalf("expected a positive stub score, got %+v", sc)
	}
}
