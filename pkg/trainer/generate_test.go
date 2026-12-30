package trainer_test

import (
	"strings"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/trainer"
)

func TestUniqueStubNeverCopiesExpected(t *testing.T) {
	g := trainer.UniqueStubGenerator{}
	out, err := g.Generate("m1", "What is YSELF?", nil)
	if err != nil {
		t.Fatal(err)
	}
	if out == "" || strings.EqualFold(strings.TrimSpace(out), "A personal page.") {
		t.Fatalf("stub generator copied the gold answer: %q", out)
	}
	withCtx, err := g.Generate("m1", "What is YSELF?", []string{"Mine vs Everyone"})
	if err != nil {
		t.Fatal(err)
	}
	if withCtx == out {
		t.Fatal("RAG context must change the generated stand-in")
	}
}
