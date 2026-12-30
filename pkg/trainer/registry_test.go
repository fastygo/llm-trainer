package trainer_test

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/trainer"
)

func TestActionParity(t *testing.T) {
	mod := trainer.NewModule(nil, nil)
	cat := trainer.ActionCatalog()
	if len(cat) == 0 {
		t.Fatal("empty action catalog")
	}

	actions := mod.Actions()
	caps := mod.ActionCapabilities()
	tools := mod.MCPTools()
	cli := trainer.CLIActionNames()
	panel := trainer.PanelAliases()

	toolByName := map[string]bool{}
	for _, tool := range tools {
		toolByName[tool.Name] = true
		if tool.Action != tool.Name {
			t.Errorf("MCP %s action field %q", tool.Name, tool.Action)
		}
	}
	cliSet := map[string]bool{}
	for _, n := range cli {
		cliSet[n] = true
	}

	handlers := mod.Actions()
	for _, d := range cat {
		if handlers[d.Key] == nil {
			t.Errorf("handler missing for %s", d.Key)
		}
		if _, ok := actions[d.Key]; !ok {
			t.Errorf("REST Actions() missing %s", d.Key)
		}
		if caps[d.Key] != d.Cap {
			t.Errorf("capability for %s: got %q want %q", d.Key, caps[d.Key], d.Cap)
		}
		if !toolByName[d.Name()] {
			t.Errorf("MCP missing %s", d.Name())
		}
		if !cliSet[d.Name()] {
			t.Errorf("CLI missing %s", d.Name())
		}
		if d.OwnerOnly {
			if d.Cap != trainer.CapApprove {
				t.Errorf("%s owner-only must use CapApprove", d.Key)
			}
			if !strings.Contains(d.Description, "Owner-only:") {
				t.Errorf("%s MCP description must say Owner-only:", d.Key)
			}
		}
		if d.WorkerOnly && d.UI() {
			t.Errorf("%s worker-only must not be on the UI surface", d.Key)
		}
		if d.UI() {
			if panel[d.PanelAlias()] != d.Name() {
				t.Errorf("panel alias missing %s -> %s", d.PanelAlias(), d.Name())
			}
		} else if _, ok := panel[d.PanelAlias()]; ok {
			t.Errorf("worker action %s must not have a panel alias", d.Key)
		}
	}

	if len(actions) != len(cat) {
		t.Errorf("Actions() has %d keys, catalog has %d", len(actions), len(cat))
	}
	if len(tools) != len(cat) {
		t.Errorf("MCPTools() has %d, catalog has %d", len(tools), len(cat))
	}
	if len(cli) != len(cat) {
		t.Errorf("CLIActionNames() has %d, catalog has %d", len(cli), len(cat))
	}

	console := readRepoFile(t, "web/console.html")
	uiNames := extractTrainerNames(console)
	for _, d := range cat {
		if d.UI() && !uiNames[d.Name()] {
			t.Errorf("console UI missing %s", d.Name())
		}
		if d.WorkerOnly && uiNames[d.Name()] {
			t.Errorf("console UI must not expose worker action %s", d.Name())
		}
	}

	panelSrc := readRepoFile(t, "internal/app/panel.go")
	if !strings.Contains(panelSrc, "trainer.PanelAliases()") {
		t.Error("panel.go must register routes from trainer.PanelAliases()")
	}

	// Owner-only stays owner-only: REST cap == MCP RequiredCap.
	for _, tool := range tools {
		key := strings.TrimPrefix(tool.Name, "trainer.")
		if caps[key] != tool.RequiredCap {
			t.Errorf("%s REST cap %q != MCP cap %q", tool.Name, caps[key], tool.RequiredCap)
		}
	}
}

func TestParityMatrixDoc(t *testing.T) {
	want := renderParityMatrix()
	got := readRepoFile(t, "docs/parity-matrix.md")
	if got != want {
		t.Fatalf("docs/parity-matrix.md is stale; expected:\n%s", want)
	}
}

func renderParityMatrix() string {
	var b strings.Builder
	b.WriteString("# Action parity matrix\n\n")
	b.WriteString("Generated from `trainer.ActionCatalog()`. REST, MCP, and CLI always match.\n")
	b.WriteString("UI is the operator console and panel. Worker-only actions are CLI/REST/MCP only.\n\n")
	b.WriteString("| Action | REST | MCP | CLI | UI | Owner-only | Worker-only |\n")
	b.WriteString("| --- | --- | --- | --- | --- | --- | --- |\n")
	yes := func(v bool) string {
		if v {
			return "yes"
		}
		return "no"
	}
	for _, d := range trainer.ActionCatalog() {
		b.WriteString("| `")
		b.WriteString(d.Name())
		b.WriteString("` | yes | yes | yes | ")
		b.WriteString(yes(d.UI()))
		b.WriteString(" | ")
		b.WriteString(yes(d.OwnerOnly))
		b.WriteString(" | ")
		b.WriteString(yes(d.WorkerOnly))
		b.WriteString(" |\n")
	}
	return b.String()
}

func extractTrainerNames(src string) map[string]bool {
	re := regexp.MustCompile(`trainer\.[a-z0-9_.]+`)
	out := map[string]bool{}
	for _, m := range re.FindAllString(src, -1) {
		out[m] = true
	}
	return out
}

func readRepoFile(t *testing.T, rel string) string {
	t.Helper()
	dir, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 8; i++ {
		p := filepath.Join(dir, rel)
		b, err := os.ReadFile(p)
		if err == nil {
			return string(b)
		}
		dir = filepath.Dir(dir)
	}
	t.Fatalf("missing %s", rel)
	return ""
}
