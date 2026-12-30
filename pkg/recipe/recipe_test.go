package recipe_test

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/basemodel"
	"github.com/fastygo/llm-trainer/pkg/recipe"
)

func TestValidateQwenPreset(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("..", "..", "testdata", "recipes", "qwen3-1.7b.json"))
	if err != nil {
		t.Fatal(err)
	}
	res := recipe.Validate(raw)
	if !res.Valid {
		t.Fatalf("qwen recipe: %+v", res.Errors)
	}
	if res.Catalog == nil || res.Catalog.ID != "qwen3-1.7b" {
		t.Fatalf("catalog: %+v", res.Catalog)
	}
}

func TestValidateRefusesQ4AndOversize(t *testing.T) {
	res := recipe.ValidateMap(map[string]any{
		"baseModel":   "Qwen/Qwen3-1.7B",
		"method":      "lora",
		"exportQuant": "gguf_q4_k_m",
	})
	if res.Valid {
		t.Fatal("Q4 must be refused")
	}
	joined := strings.Join(res.Errors, " ")
	if !strings.Contains(joined, "Q8_0") && !strings.Contains(joined, "gguf_q8_0") {
		t.Fatalf("want Q8_0 reason, got %v", res.Errors)
	}

	over := recipe.ValidateMap(map[string]any{
		"baseModel": "mistralai/Mistral-Nemo-Instruct-2407",
		"method":    "lora",
	})
	if over.Valid || !strings.Contains(strings.Join(over.Errors, " "), "8B") {
		t.Fatalf("12B must be refused: %+v", over.Errors)
	}
}

func TestValidateRefusesUnsupportedGgufConvert(t *testing.T) {
	res := recipe.ValidateMap(map[string]any{
		"baseModel":   "muse-glimmer",
		"method":      "mnrl",
		"exportQuant": "gguf_q8_0",
	})
	if res.Valid {
		t.Fatal("muse-glimmer must not take the Q8_0 path")
	}
	joined := strings.Join(res.Errors, " ")
	if !strings.Contains(joined, "ggufConvert") && !strings.Contains(joined, "llama.cpp") {
		t.Fatalf("want llama.cpp/ggufConvert reason, got %v", res.Errors)
	}
}

func TestValidateExplicitTargetModules(t *testing.T) {
	res := recipe.ValidateMap(map[string]any{
		"baseModel":        "Qwen/Qwen3-1.7B",
		"method":           "lora",
		"targetModules":    "explicit",
		"targetModuleList": []any{},
		"exportQuant":      "gguf_q8_0",
	})
	if res.Valid {
		t.Fatal("empty targetModuleList must fail")
	}
	ok := recipe.ValidateMap(map[string]any{
		"baseModel":        "Qwen/Qwen3-1.7B",
		"method":           "lora",
		"targetModules":    "explicit",
		"targetModuleList": []any{"q_proj", "v_proj"},
		"exportQuant":      "gguf_q8_0",
	})
	if !ok.Valid {
		t.Fatalf("explicit list: %+v", ok.Errors)
	}
}

func TestValidateSmokeEmbeddingGguf(t *testing.T) {
	res := recipe.ValidateMap(map[string]any{
		"preset":      "smoke",
		"baseModel":   "sentence-transformers/all-MiniLM-L6-v2",
		"method":      "mnrl",
		"exportQuant": "gguf_q8_0",
	})
	if !res.Valid {
		t.Fatalf("smoke embedding Q8_0: %+v", res.Errors)
	}
}

func TestPresetsHaveQ8OnlyAndStatuses(t *testing.T) {
	got := map[string]recipe.Preset{}
	for _, p := range recipe.Presets() {
		got[p.ID] = p
		eq, _ := p.Recipe["exportQuant"].(string)
		if eq != "gguf_q8_0" {
			t.Errorf("%s exportQuant=%v", p.ID, p.Recipe["exportQuant"])
		}
		raw, _ := json.Marshal(p.Recipe)
		res := recipe.Validate(raw)
		if !res.Valid {
			t.Errorf("preset %s invalid: %v", p.ID, res.Errors)
		}
	}
	if got["qwen3-1.7b"].Status != "supported" {
		t.Fatalf("qwen status: %s", got["qwen3-1.7b"].Status)
	}
	for _, id := range []string{"gemma-4-e2b", "gemma-4-e4b", "lfm2-1.2b"} {
		if got[id].Status != "to-verify" {
			t.Errorf("%s should be to-verify, got %s", id, got[id].Status)
		}
	}
}

func TestCatalogGgufConvertFlags(t *testing.T) {
	mini := basemodel.Lookup("smoke-minilm")
	if mini == nil || !mini.GgufConvert || mini.ExportQuant != "gguf_q8_0" {
		t.Fatalf("MiniLM smoke must be Q8_0 convert-supported: %+v", mini)
	}
	muse := basemodel.Lookup("muse-glimmer")
	if muse == nil || muse.GgufConvert {
		t.Fatalf("muse-glimmer must not be ggufConvert: %+v", muse)
	}
	v := basemodel.CheckGgufConvert("muse-glimmer", "")
	if v.OK || !strings.Contains(v.Reason, "llama.cpp") {
		t.Fatalf("unsupported reason: %+v", v)
	}
	if v := basemodel.CheckGgufConvert("sentence-transformers/all-MiniLM-L6-v2", ""); !v.OK {
		t.Fatalf("minilm: %+v", v)
	}
	if v := basemodel.CheckGgufConvert("/tmp/tiny-bert", "smoke"); !v.OK {
		t.Fatalf("smoke local: %+v", v)
	}
	if v := basemodel.CheckGgufConvert("mystery-embed-arch", ""); v.OK {
		t.Fatalf("unknown must refuse Q8_0: %+v", v)
	}
}

func TestGgufConvertVerdictSyntheticUnsupported(t *testing.T) {
	v := basemodel.GgufConvertVerdict(basemodel.Entry{
		ID: "custom-embed", GgufConvert: false, GgufConvertNote: "no converter for this graph",
	})
	if v.OK || !strings.Contains(v.Reason, "no converter") {
		t.Fatalf("%+v", v)
	}
}
