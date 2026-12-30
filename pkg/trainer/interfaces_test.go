package trainer_test

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/gpu"
	"github.com/fastygo/llm-trainer/pkg/langfuse"
	"github.com/fastygo/llm-trainer/pkg/trainer"
	"github.com/fastygo/server/pkg/domain"
)

func TestCLIActionNamesMatchMCP(t *testing.T) {
	names := trainer.CLIActionNames()
	want := []string{
		"trainer.validate", "trainer.preview", "trainer.langfuse.import", "trainer.gpu.start",
		"trainer.eval.score_config", "trainer.eval.compare", "trainer.eval.reviewer_queue",
		"trainer.models.bases",
	}
	set := map[string]bool{}
	for _, n := range names {
		set[n] = true
	}
	for _, n := range want {
		if !set[n] {
			t.Errorf("CLI/MCP missing %s (have %v)", n, names)
		}
	}
}

func TestGPUStartRequiresApprovedRun(t *testing.T) {
	svc, mod, admin := setup(t)
	ctx := context.Background()
	fake := &gpu.Fake{}
	mod.SetGPU(fake)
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
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.gpu.start", mustJSON(t, map[string]any{
		"runId": runID, "workerToken": "wt",
	})); err == nil {
		t.Fatal("gpu start before approve must fail")
	}
	quote, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.gpu.quote", mustJSON(t, map[string]any{
		"runId": runID, "gpuType": "a100",
	}))
	if err != nil {
		t.Fatal(err)
	}
	if quote.(map[string]any)["quote"] == nil {
		t.Fatalf("quote: %+v", quote)
	}
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.runs.approve", mustJSON(t, map[string]any{"runId": runID})); err != nil {
		t.Fatal(err)
	}
	started, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.gpu.start", mustJSON(t, map[string]any{
		"runId": runID, "workerToken": "wt",
	}))
	if err != nil {
		t.Fatal(err)
	}
	if started.(map[string]any)["instance"] == nil {
		t.Fatalf("start: %+v", started)
	}
}

func TestLangfuseImportFromFakeServer(t *testing.T) {
	svc, mod, admin := setup(t)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/api/public/v2/datasets":
			w.Write([]byte(`{"data":[{"id":"d1","name":"lf-ds","description":"from langfuse"}]}`))
		case "/api/public/dataset-items":
			w.Write([]byte(`{"data":[{"id":"it1","datasetName":"lf-ds","input":"What is YSELF?","expectedOutput":"A personal page."}]}`))
		case "/api/public/v2/scores":
			w.Write([]byte(`{"data":[{"id":"sc1","name":"clarity","value":0.88,"traceId":"it1","comment":"ok"}]}`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()
	mod.SetLangfuse(&langfuse.Client{BaseURL: srv.URL, PublicKey: "pk", SecretKey: "sk", HTTPClient: srv.Client()})
	out, err := svc.ExecuteAction(context.Background(), admin, testServerDataset, "trainer.langfuse.import", mustJSON(t, map[string]any{}))
	if err != nil {
		t.Fatal(err)
	}
	wrap := out.(map[string]any)
	if asIntTest(wrap["datasets"]) < 1 || asIntTest(wrap["items"]) < 1 || asIntTest(wrap["scores"]) < 1 {
		t.Fatalf("import: %+v", wrap)
	}
}

func TestScoreConfigAndCompare(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	cfg, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.eval.score_config", mustJSON(t, map[string]any{
		"suiteId": "default-eval",
		"save":    true,
		"config":  map[string]any{"threshold": 0.75, "judge": "gigachat-4-708b"},
	}))
	if err != nil {
		t.Fatal(err)
	}
	got := cfg.(map[string]any)["config"].(trainer.ScoreConfig)
	if got.Threshold != 0.75 {
		t.Fatalf("config: %+v", got)
	}
	left, err := svc.CreateRecord(ctx, admin, testServerDataset, trainer.ColExperiments, "", map[string]any{
		"name": "a", "suiteId": "default-eval", "status": "succeeded",
		"summary": trainer.ArenaSummary{Mean: 0.6, Passed: false},
	})
	if err != nil {
		t.Fatal(err)
	}
	right, err := svc.CreateRecord(ctx, admin, testServerDataset, trainer.ColExperiments, "", map[string]any{
		"name": "b", "suiteId": "default-eval", "status": "succeeded",
		"summary": trainer.ArenaSummary{Mean: 0.8, Passed: true},
	})
	if err != nil {
		t.Fatal(err)
	}
	cmp, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.eval.compare", mustJSON(t, map[string]any{
		"leftId": left.ID, "rightId": right.ID,
	}))
	if err != nil {
		t.Fatal(err)
	}
	if cmp.(map[string]any)["delta"].(float64) != 0.2 {
		t.Fatalf("compare: %+v", cmp)
	}
}
