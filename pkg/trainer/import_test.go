package trainer_test

import (
	"context"
	"strings"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/trainer"
)

const fourTypes = `{"id":"c1","schema_version":"1.0","type":"conversation","messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello","generator":"Qwen/Qwen3-1.7B"}],"provenance":{"turns":[{"message_index":1,"target":"messages","model":"Qwen/Qwen3-1.7B","provider":"local","license":"Apache-2.0","training_allowed":true}]}}
{"id":"f1","schema_version":"1.0","type":"feedback","messages":[{"role":"user","content":"Price?"},{"role":"assistant","content":"Unknown","generator":"godudy-rag"}],"signal":{"kind":"thumbs_down","strength":"medium"},"provenance":{"turns":[{"message_index":1,"target":"messages","model":"godudy-rag","provider":"local","license":"owner","training_allowed":true}]}}
{"id":"s1","schema_version":"1.0","type":"sft","messages":[{"role":"user","content":"What is YSELF?"},{"role":"assistant","content":"A personal page, not a social network.","generator":"GigaChat/GigaChat-4-708B-A41"}],"provenance":{"turns":[{"message_index":1,"target":"messages","model":"GigaChat/GigaChat-4-708B-A41","provider":"cloud_ru","license":"MIT","training_allowed":true}]},"split":"train"}
{"id":"d1","schema_version":"1.0","type":"dpo","messages":[{"role":"user","content":"Can I withdraw training data?"}],"chosen":[{"role":"assistant","content":"Future data stops; already transferred data stays.","generator":"human_edit"}],"rejected":[{"role":"assistant","content":"Yes, delete everything now.","generator":"Qwen/Qwen3-1.7B"}],"provenance":{"turns":[{"message_index":0,"target":"chosen","model":"human_edit","provider":"local","license":"user-content","training_allowed":true},{"message_index":0,"target":"rejected","model":"Qwen/Qwen3-1.7B","provider":"local","license":"Apache-2.0","training_allowed":true}]}}
`

func TestImportFourTypesAndRejectFrontier(t *testing.T) {
	svc, _, admin := setup(t)
	ctx := context.Background()

	out, err := svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId":     "godudy-ds-v0",
		"createDataset": true,
		"name":          "GoDudY v0",
		"jsonl":         fourTypes,
	}))
	if err != nil {
		t.Fatal(err)
	}
	rep := out.(trainer.ImportReport)
	if rep.Accepted != 4 || rep.Rejected != 0 {
		t.Fatalf("expected 4 accepted, got %+v", rep)
	}

	frontier := `{"id":"bad1","schema_version":"1.0","type":"sft","messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"A","generator":"claude-3.5-sonnet"}],"provenance":{"turns":[{"message_index":1,"target":"messages","model":"claude-3.5-sonnet","provider":"anthropic","license":"proprietary","training_allowed":true}]}}
{"id":"bad2","schema_version":"1.0","type":"sft","messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"A","generator":"gpt-4o"}],"provenance":{"turns":[{"message_index":1,"target":"messages","model":"gpt-4o","provider":"openai","license":"proprietary","training_allowed":true}]}}
{"id":"bad3","schema_version":"1.0","type":"sft","messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"A","generator":"gemini-pro"}],"provenance":{"turns":[{"message_index":1,"target":"messages","model":"gemini-pro","provider":"google","license":"proprietary","training_allowed":true}]}}
{"id":"bad4","schema_version":"1.0","type":"sft","messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"A","generator":"grok-3"}],"provenance":{"turns":[{"message_index":1,"target":"messages","model":"grok-3","provider":"xai","license":"proprietary","training_allowed":true}]}}
`
	out, err = svc.ExecuteAction(ctx, admin, testServerDataset, "trainer.import_jsonl", mustJSON(t, map[string]any{
		"datasetId":     "godudy-ds-v0",
		"createDataset": false,
		"jsonl":         frontier,
	}))
	if err != nil {
		t.Fatal(err)
	}
	rep = out.(trainer.ImportReport)
	if rep.Accepted != 0 || rep.Rejected != 4 {
		t.Fatalf("expected 4 frontier rejects, got %+v", rep)
	}
	joined := ""
	for _, iss := range rep.Issues {
		joined += iss.Reason + " "
	}
	for _, tok := range []string{"claude", "gpt-4", "gemini", "grok"} {
		if !strings.Contains(strings.ToLower(joined), tok) && !strings.Contains(strings.ToLower(joined), "forbidden") && !strings.Contains(strings.ToLower(joined), "disallowed") && !strings.Contains(strings.ToLower(joined), "frontier") {
			// reasons mention the forbidden token or the generic forbidden message
			if !strings.Contains(strings.ToLower(joined), "forbidden") {
				t.Errorf("expected a frontier reason covering %s in %q", tok, joined)
			}
		}
	}

	items, err := svc.ListRecords(ctx, admin, testServerDataset, trainer.ColDatasetItems)
	if err != nil {
		t.Fatal(err)
	}
	if len(items) != 4 {
		t.Fatalf("frontier rows must not be stored, got %d items", len(items))
	}
}
