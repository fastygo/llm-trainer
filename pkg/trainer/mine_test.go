package trainer_test

import (
	"context"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/trainer"
)

const retrievalMine = `{"id":"m1","contract":"llm-trainer/v1","type":"retrieval","query":{"text":"What is YSELF personal page?","generator":"human_edit"},"positives":[{"text":"YSELF is a personal page, not a social network.","sourceId":"doc-yself"}],"provenance":{"turns":[{"target":"query","model":"human_edit","provider":"local","license":"user-content","training_allowed":true}]}` + gates + `}
{"id":"m2","contract":"llm-trainer/v1","type":"retrieval","query":{"text":"chat messenger features","generator":"human_edit"},"positives":[{"text":"A real-time chat messenger with channels.","sourceId":"doc-chat"}],"provenance":{"turns":[{"target":"query","model":"human_edit","provider":"local","license":"user-content","training_allowed":true}]}` + gates + `}
{"id":"m3","contract":"llm-trainer/v1","type":"retrieval","query":{"text":"weather rain tomorrow","generator":"human_edit"},"positives":[{"text":"Tomorrow rain is expected in the evening.","sourceId":"doc-weather"}],"provenance":{"turns":[{"target":"query","model":"human_edit","provider":"local","license":"user-content","training_allowed":true}]}` + gates + `}
`

func TestMineHardNegativesPublishesNewVersion(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	imp, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ret-ds", "createDataset": true, "jsonl": retrievalMine,
	}))
	if err != nil {
		t.Fatal(err)
	}
	before := imp.(trainer.ImportReport).VersionHash
	out, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.datasets.mine_hard_negatives", mustJSON(t, map[string]any{
		"datasetId": "ret-ds", "k": 2, "method": "bm25",
	}))
	if err != nil {
		t.Fatal(err)
	}
	wrap := out.(map[string]any)
	if asIntTest(wrap["updated"]) != 3 {
		t.Fatalf("updated: %v", wrap["updated"])
	}
	hash, _ := wrap["hash"].(string)
	if hash == "" || hash == before {
		t.Fatalf("mining must publish a new content hash, before=%s after=%s", before, hash)
	}
	item, err := svc.GetRecord(ctx, admin, testServerDataset, trainer.ColDatasetItems, "m1")
	if err != nil {
		t.Fatal(err)
	}
	negs := item.Data["hardNegatives"]
	if negs == nil {
		t.Fatal("hardNegatives missing")
	}
}

func TestMineModelRequiresVectors(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ret-ds", "createDataset": true, "jsonl": retrievalLine,
	})); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.datasets.mine_hard_negatives", mustJSON(t, map[string]any{
		"datasetId": "ret-ds", "method": "model",
	})); err == nil {
		t.Fatal("model mining without vectors must fail")
	}
}

func TestRetrievalEvalBeatsBaseAndPromote(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	val := `{"id":"r-val","contract":"llm-trainer/v1","type":"retrieval","query":{"text":"What is YSELF?","generator":"human_edit"},"positives":[{"text":"A personal page.","sourceId":"doc-1"}],"hardNegatives":[{"text":"A chat app.","sourceId":"doc-chat"}],"provenance":{"turns":[{"target":"query","model":"human_edit","provider":"local","license":"user-content","training_allowed":true}]},"consent":{"purposes":["llm_training"]},"anonymization":{"status":"redacted"},"review":{"status":"approved"},"split":"validation"}`
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ret-ds", "createDataset": true, "jsonl": retrievalLine + val,
	})); err != nil {
		t.Fatal(err)
	}
	modelID := succeedEmbeddingStub(t, svc, admin, "ret-ds", "emb-1")

	cand := map[string][]float64{
		"r-val":    {1, 0},
		"doc-1":    {1, 0},
		"doc-chat": {0, 1},
	}
	base := map[string][]float64{
		"r-val":    {1, 0},
		"doc-1":    {0, 1},
		"doc-chat": {1, 0},
	}
	arena, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.eval.retrieval", mustJSON(t, map[string]any{
		"datasetId":        "ret-ds",
		"modelId":          modelID,
		"baseModelId":      "base-open-embed",
		"split":            "validation",
		"candidateVectors": cand,
		"baseVectors":      base,
	}))
	if err != nil {
		t.Fatal(err)
	}
	wrap := arena.(map[string]any)
	if wrap["passed"] != true {
		t.Fatalf("candidate should beat base: %+v", wrap)
	}
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.models.promote", mustJSON(t, map[string]any{
		"modelId": modelID,
	})); err != nil {
		t.Fatalf("promote after beating base: %v", err)
	}
	got, err := svc.GetRecord(ctx, admin, testServerDataset, trainer.ColModels, modelID)
	if err != nil {
		t.Fatal(err)
	}
	if got.Data["promoted"] != true {
		t.Fatal("model should be promoted")
	}
}

func TestRetrievalEvalDoesNotPromoteIfWorseThanBase(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	val := `{"id":"r-val","contract":"llm-trainer/v1","type":"retrieval","query":{"text":"What is YSELF?","generator":"human_edit"},"positives":[{"text":"A personal page.","sourceId":"doc-1"}],"hardNegatives":[{"text":"A chat app.","sourceId":"doc-chat"}],"provenance":{"turns":[{"target":"query","model":"human_edit","provider":"local","license":"user-content","training_allowed":true}]},"consent":{"purposes":["llm_training"]},"anonymization":{"status":"redacted"},"review":{"status":"approved"},"split":"validation"}`
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ret-ds", "createDataset": true, "jsonl": retrievalLine + val,
	})); err != nil {
		t.Fatal(err)
	}
	modelID := succeedEmbeddingStub(t, svc, admin, "ret-ds", "emb-2")
	worse := map[string][]float64{
		"r-val":    {1, 0},
		"doc-1":    {0, 1},
		"doc-chat": {1, 0},
	}
	better := map[string][]float64{
		"r-val":    {1, 0},
		"doc-1":    {1, 0},
		"doc-chat": {0, 1},
	}
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.eval.retrieval", mustJSON(t, map[string]any{
		"datasetId": "ret-ds", "modelId": modelID, "split": "validation",
		"candidateVectors": worse, "baseVectors": better,
	})); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.models.promote", mustJSON(t, map[string]any{
		"modelId": modelID,
	})); err == nil {
		t.Fatal("worse embedding must not promote")
	}
}

