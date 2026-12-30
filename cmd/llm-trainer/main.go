// Command llm-trainer runs the LLM Trainer host: REST, MCP, optional panel, and a console UI.
package main

import (
	"context"
	"embed"
	"flag"
	"fmt"
	"io/fs"
	"log"
	"os"
	"os/signal"
	"syscall"

	"github.com/fastygo/llm-trainer/internal/app"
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
	default:
		usage()
		os.Exit(2)
	}
}

func usage() {
	fmt.Fprintf(os.Stderr, `llm-trainer %s

Usage:
  llm-trainer serve
  llm-trainer install
  llm-trainer import --file testdata/sample.jsonl --dataset godudy-ds-v0
  llm-trainer version

Environment:
  LLMTRAINER_ENV       dev|production (default production)
  LLMTRAINER_DATA      data directory (default data)
  LLMTRAINER_DSN       sqlite://... or postgres://...
  LLMTRAINER_LISTEN    listen address (default 127.0.0.1:8080)
  LLMTRAINER_OFFLINE   1 (default) uses OfflinePrincipal for REST/MCP
  LLMTRAINER_PATH      panel path (default /admin)
  CLOUDRU_API_KEY      GigaChat judge key (optional; stub is the default)
  LLAMA_CPP_DIR        llama.cpp checkout for real GGUF Q8_0 conversion
`, app.Version)
}
