// Command llm-trainer runs the LLM Trainer host: REST, MCP, optional panel, and a console UI.
package main

import (
	"bytes"
	"context"
	"embed"
	"encoding/json"
	"flag"
	"fmt"
	"io/fs"
	"log"
	"os"
	"os/signal"
	"strings"
	"syscall"

	"github.com/fastygo/llm-trainer/internal/app"
	"github.com/fastygo/llm-trainer/pkg/apiclient"
	"github.com/fastygo/llm-trainer/pkg/recipe"
	"github.com/fastygo/llm-trainer/pkg/record"
	"github.com/fastygo/llm-trainer/pkg/trainer"
)

//go:embed all:dist
var dist embed.FS

func main() {
	ui, err := fs.Sub(dist, "dist")
	if err != nil {
		panic(err)
	}
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	switch os.Args[1] {
	case "serve":
		rt, err := app.Open(ctx, ui)
		if err != nil {
			log.Fatal(err)
		}
		defer rt.Close()
		if err := app.Serve(ctx, rt.Handler); err != nil {
			log.Fatal(err)
		}
	case "install":
		if err := app.Install(ctx); err != nil {
			log.Fatal(err)
		}
	case "validate":
		if err := runValidate(os.Args[2:]); err != nil {
			log.Fatal(err)
		}
	case "import":
		fs := flag.NewFlagSet("import", flag.ExitOnError)
		file := fs.String("file", "", "JSONL file")
		ds := fs.String("dataset", "godudy-ds-v0", "training dataset id")
		create := fs.Bool("create", true, "create the training dataset if missing")
		_ = fs.Parse(os.Args[2:])
		if *file == "" {
			log.Fatal("import --file is required")
		}
		if err := app.ImportFile(ctx, *ds, *file, *create); err != nil {
			log.Fatal(err)
		}
	case "version":
		fmt.Println(app.Version)
	case "actions":
		for _, name := range trainer.CLIActionNames() {
			fmt.Println(name)
		}
	case "action":
		if err := runAction(os.Args[2:]); err != nil {
			log.Fatal(err)
		}
	default:
		usage()
		os.Exit(2)
	}
}

func runValidate(args []string) error {
	fs := flag.NewFlagSet("validate", flag.ExitOnError)
	jsonOut := fs.Bool("json", false, "machine-readable JSON report")
	_ = fs.Parse(args)
	if fs.NArg() < 1 {
		return fmt.Errorf("validate: file path is required")
	}
	path := fs.Arg(0)
	if isRecipeFile(path) {
		raw, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		res := recipe.Validate(raw)
		if *jsonOut {
			enc := json.NewEncoder(os.Stdout)
			enc.SetEscapeHTML(false)
			if err := enc.Encode(res); err != nil {
				return err
			}
		} else {
			if res.Valid {
				fmt.Println("recipe valid")
			} else {
				for _, e := range res.Errors {
					fmt.Println(e)
				}
			}
		}
		if !res.Valid {
			os.Exit(1)
		}
		return nil
	}
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	rep := record.ValidateJSONL(f, path)
	if *jsonOut {
		enc := json.NewEncoder(os.Stdout)
		enc.SetEscapeHTML(false)
		if err := enc.Encode(rep); err != nil {
			return err
		}
	} else {
		fmt.Print(rep.FormatHuman())
	}
	if !rep.Valid {
		os.Exit(1)
	}
	return nil
}

func runAction(args []string) error {
	fs := flag.NewFlagSet("action", flag.ExitOnError)
	base := fs.String("base-url", envOr("LLMTRAINER_BASE", "http://127.0.0.1:8080"), "API base URL")
	ds := fs.String("dataset", "trainer", "server dataset id")
	token := fs.String("token", os.Getenv("LLMTRAINER_OWNER_TOKEN"), "bearer token")
	input := fs.String("input", "{}", "JSON payload")
	_ = fs.Parse(args)
	if fs.NArg() < 1 {
		return fmt.Errorf("action name is required (see llm-trainer actions)")
	}
	name := fs.Arg(0)
	var payload any
	if err := json.Unmarshal([]byte(*input), &payload); err != nil {
		return fmt.Errorf("input JSON: %w", err)
	}
	c := &apiclient.Client{BaseURL: *base, Dataset: *ds, Token: *token}
	raw, err := c.Action(name, payload)
	if err != nil {
		return err
	}
	fmt.Println(string(raw))
	return nil
}

func isRecipeFile(path string) bool {
	low := strings.ToLower(path)
	if strings.HasSuffix(low, ".jsonl") {
		return false
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return false
	}
	trim := bytes.TrimSpace(raw)
	if len(trim) == 0 || trim[0] != '{' {
		return false
	}
	var m map[string]any
	if json.Unmarshal(trim, &m) != nil {
		return false
	}
	_, hasBase := m["baseModel"]
	_, hasType := m["type"]
	return hasBase && !hasType
}

func envOr(k, fallback string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return fallback
}

func usage() {
	fmt.Fprintf(os.Stderr, `llm-trainer %s

Usage:
  llm-trainer serve
  llm-trainer install
  llm-trainer validate [--json] testdata/sample.jsonl
  llm-trainer validate [--json] testdata/recipes/qwen3-1.7b.json
  llm-trainer import --file testdata/sample.jsonl --dataset godudy-ds-v0
  llm-trainer actions
  llm-trainer action trainer.preview --input '{}'
  llm-trainer version

Environment: see docs/deploy-client.md (owner fills tokens and URLs; never print secrets).
`, app.Version)
}
