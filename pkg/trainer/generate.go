package trainer

import (
	"crypto/sha256"
	"encoding/hex"
)

// Generator produces a model-version answer for an eval case. The stub generator
// never copies the reference expected text.
type Generator interface {
	Generate(modelID, input string, context []string) (string, error)
}

// UniqueStubGenerator emits a unique stand-in so the arena cannot score the gold answer.
type UniqueStubGenerator struct{}

func (UniqueStubGenerator) Generate(modelID, input string, context []string) (string, error) {
	h := sha256.New()
	h.Write([]byte(modelID))
	h.Write([]byte{0})
	h.Write([]byte(input))
	h.Write([]byte{0})
	for _, c := range context {
		h.Write([]byte(c))
		h.Write([]byte{0})
	}
	return "generated:" + hex.EncodeToString(h.Sum(nil)[:8]), nil
}
