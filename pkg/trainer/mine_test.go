package trainer_test

import (
	"context"
	"strings"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/embedder"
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

const retrievalVal = `{"id":"r-val","contract":"llm-trainer/v1","type":"retrieval","query":{"text":"What is YSELF?","generator":"human_edit"},"positives":[{"text":"A personal page.","sourceId":"doc-1"}],"hardNegatives":[{"text":"A chat app.","sourceId":"doc-chat"}],"provenance":{"turns":[{"target":"query","model":"human_edit","provider":"local","license":"user-content","training_allowed":true}]},"consent":{"purposes":["llm_training"]},"anonymization":{"status":"redacted"},"review":{"status":"approved"},"split":"validation"}`

type rankEncoder struct {
	candidatePath string
	invert        bool
}

func (e rankEncoder) Encode(_ context.Context, modelPath string, items []embedder.Item) (map[string][]float64, error) {
	candidate := modelPath == e.candidatePath || (e.candidatePath != "" && strings.HasPrefix(modelPath, e.candidatePath))
	if e.invert {
		candidate = !candidate
	}
	out := map[string][]float64{}
	for _, it := range items {
		low := strings.ToLower(it.Text)
		pos := strings.Contains(low, "personal") || strings.Contains(low, "yself") || strings.Contains(low, "page")
		if candidate {
			if it.Role == "query" || pos {
				out[it.ID] = []float64{1, 0}
			} else {
				out[it.ID] = []float64{0, 1}
			}
			continue
		}
		if it.Role == "query" {
			out[it.ID] = []float64{1, 0}
		} else if pos {
			out[it.ID] = []float64{0, 1}
		} else {
			out[it.ID] = []float64{1, 0}
		}
	}
	return out, nil
}

func TestRetrievalEvalBeatsBaseAndPromote(t *testing.T) {
	svc, mod, admin := setup(t)
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ret-ds", "createDataset": true, "jsonl": retrievalLine + retrievalVal,
	})); err != nil {
		t.Fatal(err)
	}
	modelID, adapter := succeedEmbeddingModel(t, svc, admin, "ret-ds", "emb-1", false, nil)
	mod.SetEncoder(rankEncoder{candidatePath: adapter})
	arena, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.eval.retrieval", mustJSON(t, map[string]any{
		"datasetId": "ret-ds",
		"modelId":   modelID,
		"split":     "validation",
	}))
	if err != nil {
		t.Fatal(err)
	}
	wrap := arena.(map[string]any)
	if wrap["passed"] != true {
		t.Fatalf("trainer-computed candidate should beat base: %+v", wrap)
	}
	if wrap["diagnostic"] == true {
		t.Fatal("computed eval must not be diagnostic")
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
	svc, mod, admin := setup(t)
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ret-ds", "createDataset": true, "jsonl": retrievalLine + retrievalVal,
	})); err != nil {
		t.Fatal(err)
	}
	modelID, adapter := succeedEmbeddingModel(t, svc, admin, "ret-ds", "emb-2", false, nil)
	mod.SetEncoder(rankEncoder{candidatePath: adapter, invert: true})
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.eval.retrieval", mustJSON(t, map[string]any{
		"datasetId": "ret-ds", "modelId": modelID, "split": "validation",
	})); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.models.promote", mustJSON(t, map[string]any{
		"modelId": modelID,
	})); err == nil {
		t.Fatal("worse embedding must not promote")
	}
}

func TestPromoteRefusedForCallerSuppliedVectors(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ret-ds", "createDataset": true, "jsonl": retrievalLine + retrievalVal,
	})); err != nil {
		t.Fatal(err)
	}
	modelID, _ := succeedEmbeddingModel(t, svc, admin, "ret-ds", "emb-caller", false, nil)
	cand := map[string][]float64{"r-val": {1, 0}, "doc-1": {1, 0}, "doc-chat": {0, 1}}
	base := map[string][]float64{"r-val": {1, 0}, "doc-1": {0, 1}, "doc-chat": {1, 0}}
	arena, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.eval.retrieval", mustJSON(t, map[string]any{
		"datasetId": "ret-ds", "modelId": modelID, "split": "validation",
		"candidateVectors": cand, "baseVectors": base,
	}))
	if err != nil {
		t.Fatal(err)
	}
	wrap := arena.(map[string]any)
	if wrap["passed"] == true {
		t.Fatal("caller-supplied vectors must not pass a promotable eval")
	}
	if wrap["diagnostic"] != true {
		t.Fatal("caller-supplied vectors must be tagged diagnostic")
	}
	_, err = svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.models.promote", mustJSON(t, map[string]any{
		"modelId": modelID,
	}))
	if err == nil {
		t.Fatal("promote must be refused for caller-supplied vectors")
	}
	if !strings.Contains(err.Error(), "caller-supplied") {
		t.Fatalf("want caller-supplied error, got %v", err)
	}
}

func TestPromoteRefusedForStubTaggedRetrievalEval(t *testing.T) {
	svc, mod, admin := setup(t)
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ret-ds", "createDataset": true, "jsonl": retrievalLine + retrievalVal,
	})); err != nil {
		t.Fatal(err)
	}
	modelID, adapter := succeedEmbeddingModel(t, svc, admin, "ret-ds", "emb-stub", true, nil)
	mod.SetEncoder(rankEncoder{candidatePath: adapter})
	arena, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.eval.retrieval", mustJSON(t, map[string]any{
		"datasetId": "ret-ds", "modelId": modelID, "split": "validation",
	}))
	if err != nil {
		t.Fatal(err)
	}
	wrap := arena.(map[string]any)
	if wrap["passed"] == true {
		t.Fatal("stub-tagged retrieval eval must not pass")
	}
	_, err = svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.models.promote", mustJSON(t, map[string]any{
		"modelId": modelID,
	}))
	if err == nil {
		t.Fatal("promote must be refused for a stub-tagged eval")
	}
	if !strings.Contains(err.Error(), "stub") {
		t.Fatalf("want stub error, got %v", err)
	}
}

func TestPromoteRefusedForThresholdNotFromRecipe(t *testing.T) {
	svc, mod, admin := setup(t)
	ctx := context.Background()
	if _, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId": "ret-ds", "createDataset": true, "jsonl": retrievalLine + retrievalVal,
	})); err != nil {
		t.Fatal(err)
	}
	modelID, adapter := succeedEmbeddingModel(t, svc, admin, "ret-ds", "emb-thr", false, nil)
	mod.SetEncoder(rankEncoder{candidatePath: adapter})
	arena, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.eval.retrieval", mustJSON(t, map[string]any{
		"datasetId": "ret-ds", "modelId": modelID, "split": "validation",
		"threshold": 0.001,
	}))
	if err != nil {
		t.Fatal(err)
	}
	wrap := arena.(map[string]any)
	if wrap["passed"] == true {
		t.Fatal("caller threshold must not pass a promotable eval")
	}
	_, err = svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.models.promote", mustJSON(t, map[string]any{
		"modelId": modelID,
	}))
	if err == nil {
		t.Fatal("promote must be refused when the threshold is not from the recipe")
	}
	if !strings.Contains(err.Error(), "recipe") {
		t.Fatalf("want recipe threshold error, got %v", err)
	}
}
