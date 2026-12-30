package basemodel_test

import (
	"strings"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/basemodel"
)

func TestCatalogSeedsGoDudYBases(t *testing.T) {
	want := []string{
		"qwen3-1.7b", "gemma-3-4b", "gemma-4-e2b", "gemma-4-e4b", "lfm2-1.2b",
		"mistral-nemo-12b", "gemma-4-12b", "gemma-4-26b-a4b", "gemma-4-31b",
		"mistral-large-3", "muse-glimmer", "smoke-qwen2", "smoke-minilm",
	}
	got := map[string]basemodel.Entry{}
	for _, e := range basemodel.Catalog() {
		got[e.ID] = e
		if !e.Allowed {
			t.Errorf("%s must be listed as allowed", e.ID)
		}
		if e.ParamsB > 0 && e.ParamsB <= basemodel.MaxTrainableParamsB {
			if !e.HasRole(basemodel.RoleTrainBase) || e.HasRole(basemodel.RoleGenerator) {
				t.Errorf("small model %s must be train_base only, roles=%v", e.ID, e.Roles)
			}
		}
		if e.ParamsB > basemodel.MaxTrainableParamsB {
			if e.HasRole(basemodel.RoleTrainBase) || e.Trainable {
				t.Errorf("medium model %s must not be train_base, roles=%v", e.ID, e.Roles)
			}
			for _, role := range []string{basemodel.RoleGenerator, basemodel.RoleJudge, basemodel.RoleExampleSynth} {
				if !e.HasRole(role) {
					t.Errorf("medium model %s missing %s", e.ID, role)
				}
			}
		}
	}
	for _, id := range want {
		e, ok := got[id]
		if !ok {
			t.Fatalf("missing catalog id %s", id)
		}
		if e.HFRepo == "" || e.License == "" || len(e.Roles) == 0 {
			t.Fatalf("%s incomplete: %+v", id, e)
		}
	}

	nemo := got["mistral-nemo-12b"]
	if nemo.HFRepo != "mistralai/Mistral-Nemo-Instruct-2407" || nemo.Trainable || nemo.ParamsB <= 8 {
		t.Fatalf("nemo: %+v", nemo)
	}
	e2b := got["gemma-4-e2b"]
	if e2b.HFRepo != "google/gemma-4-E2B-it" || e2b.ParamsB != 5.1 || e2b.ParamsEffectiveB != 2.3 || !e2b.Trainable {
		t.Fatalf("gemma-4-e2b: %+v", e2b)
	}
	e4b := got["gemma-4-e4b"]
	if e4b.HFRepo != "google/gemma-4-E4B-it" || e4b.ParamsB != 8 || !e4b.Trainable {
		t.Fatalf("gemma-4-e4b: %+v", e4b)
	}
	if got["gemma-4-12b"].HFRepo != "google/gemma-4-12B-it" {
		t.Fatalf("gemma-4-12b: %+v", got["gemma-4-12b"])
	}
	if got["gemma-4-26b-a4b"].HFRepo != "google/gemma-4-26B-A4B-it" || got["gemma-4-26b-a4b"].ParamsEffectiveB != 4 {
		t.Fatalf("26b-a4b: %+v", got["gemma-4-26b-a4b"])
	}
	if got["gemma-4-31b"].HFRepo != "google/gemma-4-31B-it" {
		t.Fatalf("31b: %+v", got["gemma-4-31b"])
	}
	lfm := got["lfm2-1.2b"]
	if !strings.Contains(strings.ToLower(lfm.License), "lfm") {
		t.Fatalf("LFM license must be noted, got %q", lfm.License)
	}
}

func TestCheckAllowUnknownDenied(t *testing.T) {
	if v := basemodel.Check("Qwen/Qwen3-1.7B"); !v.OK || v.Status != "allowed" {
		t.Fatalf("qwen: %+v", v)
	}
	if v := basemodel.Check("mistral-nemo-12b"); !v.OK || v.Entry == nil || v.Entry.Trainable {
		t.Fatalf("nemo is catalogued for generator/judge: %+v", v)
	}
	if v := basemodel.Check("totally-unknown/lab-9b"); v.OK || v.Status != "unknown" {
		t.Fatalf("unknown: %+v", v)
	}
	vikhr := basemodel.Check("Vikhrmodels/Vikhr-Nemo-12B-Instruct-R-21-09-24")
	if vikhr.OK || vikhr.Status != "denied" || !strings.Contains(vikhr.Reason, "GPT-4-Turbo") {
		t.Fatalf("vikhr: %+v", vikhr)
	}
	saiga := basemodel.Check("IlyaGusev/saiga_nemo_12b")
	if saiga.OK || saiga.Status != "denied" {
		t.Fatalf("saiga: %+v", saiga)
	}
	if v := basemodel.Check("some-org/vikhr-nemo-dpo-merge"); v.OK || v.Status != "denied" {
		t.Fatalf("vikhr merge: %+v", v)
	}
	if v := basemodel.Check("community/saiga_nemo_merged"); v.OK || v.Status != "denied" {
		t.Fatalf("saiga merge: %+v", v)
	}
}

func TestCheckTrainingAcceptAtOrUnder8BRejectOversize(t *testing.T) {
	accept := []string{
		"Qwen/Qwen3-1.7B", "qwen3-1.7b", "google/gemma-4-E2B-it", "gemma-4-e4b",
		"google/gemma-4-E4B-it", "google/gemma-3-4b-it", "LiquidAI/LFM2-1.2B",
		"hf-internal-testing/tiny-random-Qwen2ForCausalLM", "sentence-transformers/all-MiniLM-L6-v2",
	}
	for _, name := range accept {
		v := basemodel.CheckTraining(name, "")
		if !v.OK || v.Status != "allowed" {
			t.Errorf("accept %s: %+v", name, v)
		}
	}

	over := []string{
		"mistralai/Mistral-Nemo-Instruct-2407",
		"google/gemma-4-12B-it",
		"google/gemma-4-26B-A4B-it",
		"google/gemma-4-31B-it",
		"mistral-large-3",
	}
	for _, name := range over {
		v := basemodel.CheckTraining(name, "")
		if v.OK || v.Status != "denied" || !strings.Contains(v.Reason, "8B") {
			t.Errorf("oversize %s: %+v", name, v)
		}
	}
	if v := basemodel.CheckTraining("mistral-nemo-12b", "smoke"); v.OK {
		t.Fatalf("smoke must not bypass the 8B cap: %+v", v)
	}
}

func TestCheckTrainingUnknownAndDenied(t *testing.T) {
	unk := basemodel.CheckTraining("totally-unknown/lab-9b", "")
	if unk.OK || unk.Status != "unknown" {
		t.Fatalf("unknown: %+v", unk)
	}
	if v := basemodel.CheckTraining("/tmp/tiny-qwen2", "smoke"); !v.OK {
		t.Fatalf("smoke local path: %+v", v)
	}
	vikhr := basemodel.CheckTraining("Vikhrmodels/Vikhr-Nemo-12B-Instruct-R-21-09-24", "smoke")
	if vikhr.OK || vikhr.Status != "denied" || !strings.Contains(vikhr.Reason, "Claude Sonnet") {
		t.Fatalf("denylist must win over smoke: %+v", vikhr)
	}
	if v := basemodel.CheckTraining("IlyaGusev/saiga_nemo_12b", ""); v.OK || v.Status != "denied" {
		t.Fatalf("saiga training: %+v", v)
	}
	muse := basemodel.CheckTraining("muse-glimmer", "")
	if muse.OK || muse.Status != "denied" {
		t.Fatalf("muse-glimmer is not a train_base: %+v", muse)
	}
}

func TestCheckRoleGeneratorJudgeExampleSynth(t *testing.T) {
	if v := basemodel.CheckRole("mistral-nemo-12b", basemodel.RoleGenerator); !v.OK {
		t.Fatalf("nemo generator: %+v", v)
	}
	if v := basemodel.CheckRole("google/gemma-4-12B-it", basemodel.RoleJudge); !v.OK {
		t.Fatalf("gemma-4-12b judge: %+v", v)
	}
	if v := basemodel.CheckRole("muse-glimmer", basemodel.RoleExampleSynth); !v.OK {
		t.Fatalf("muse-glimmer synth: %+v", v)
	}
	if v := basemodel.CheckRole("self", basemodel.RoleGenerator); !v.OK {
		t.Fatalf("self generator: %+v", v)
	}
	if v := basemodel.CheckRole("human", basemodel.RoleJudge); !v.OK {
		t.Fatalf("human judge: %+v", v)
	}
	if v := basemodel.CheckRole("gigachat-4-708b", basemodel.RoleJudge); !v.OK {
		t.Fatalf("gigachat special: %+v", v)
	}

	denyTrainAsGen := basemodel.CheckRole("Qwen/Qwen3-1.7B", basemodel.RoleGenerator)
	if denyTrainAsGen.OK || denyTrainAsGen.Status != "denied" {
		t.Fatalf("small train_base must not be a generator: %+v", denyTrainAsGen)
	}
	denyNemoTrain := basemodel.CheckRole("mistral-nemo-12b", basemodel.RoleTrainBase)
	if denyNemoTrain.OK {
		t.Fatalf("nemo must not have train_base: %+v", denyNemoTrain)
	}
	if v := basemodel.CheckRole("qwen3-1.7b", basemodel.RoleJudge); v.OK {
		t.Fatalf("qwen is not a judge: %+v", v)
	}
	if v := basemodel.CheckRole("Vikhrmodels/Vikhr-Nemo-12B", basemodel.RoleGenerator); v.OK {
		t.Fatalf("vikhr generator: %+v", v)
	}
	if v := basemodel.CheckRole("mystery-lab", basemodel.RoleJudge); v.OK || v.Status != "unknown" {
		t.Fatalf("unknown judge: %+v", v)
	}
}

func TestGenerationCandidatesAreGeneratorRoleNotTrainBase(t *testing.T) {
	ids := map[string]bool{}
	for _, e := range basemodel.GenerationCandidates() {
		ids[e.ID] = true
		if !e.HasRole(basemodel.RoleGenerator) {
			t.Fatalf("candidate without generator role: %+v", e)
		}
	}
	for _, id := range []string{"mistral-nemo-12b", "gemma-4-12b", "gemma-4-26b-a4b", "gemma-4-31b", "mistral-large-3", "muse-glimmer"} {
		if !ids[id] {
			t.Errorf("missing generator candidate %s in %v", id, ids)
		}
	}
	if ids["qwen3-1.7b"] || ids["smoke-qwen2"] {
		t.Fatalf("train_base/smoke must not be generator candidates: %v", ids)
	}

	trainIDs := map[string]bool{}
	for _, e := range basemodel.TrainableEntries() {
		trainIDs[e.ID] = true
		if !e.HasRole(basemodel.RoleTrainBase) || e.ParamsB > basemodel.MaxTrainableParamsB {
			t.Fatalf("bad trainable: %+v", e)
		}
	}
	if trainIDs["mistral-nemo-12b"] || trainIDs["gemma-4-12b"] {
		t.Fatal("medium models must not be trainable")
	}
	if !trainIDs["gemma-4-e4b"] || !trainIDs["qwen3-1.7b"] {
		t.Fatalf("trainable: %v", trainIDs)
	}
}
