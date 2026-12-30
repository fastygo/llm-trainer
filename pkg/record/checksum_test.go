package record_test

import (
	"bufio"
	"crypto/sha256"
	"encoding/hex"
	"io/fs"
	"strings"
	"testing"

	"github.com/fastygo/llm-trainer/contracts"
)

func TestContractSHA256SUMS(t *testing.T) {
	sums, err := contracts.FS.ReadFile("llm-trainer/v1/SHA256SUMS")
	if err != nil {
		t.Fatal(err)
	}
	sc := bufio.NewScanner(strings.NewReader(string(sums)))
	n := 0
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		parts := strings.Fields(line)
		if len(parts) != 2 {
			t.Fatalf("bad SHA256SUMS line %q", line)
		}
		want, name := parts[0], parts[1]
		raw, err := fs.ReadFile(contracts.FS, "llm-trainer/v1/"+name)
		if err != nil {
			t.Fatal(err)
		}
		sum := sha256.Sum256(raw)
		got := hex.EncodeToString(sum[:])
		if got != want {
			t.Errorf("%s: SHA-256 %s want %s (run scripts/hash-contracts.sh)", name, got, want)
		}
		n++
	}
	if n < 5 {
		t.Fatalf("expected 5 schema hashes, got %d", n)
	}
}
