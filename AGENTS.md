# AGENTS.md

LLM Trainer: a domain module plus starter binary on fastygo/server (Entity v3, REST, MCP, jobs)
and fastygo/core (admin panel, schema-driven resources). It is not a reimplementation of either.

Dependency direction: `fastygo/server` <- `fastygo/core` <- LLM Trainer (starter + `pkg/trainer`).

## Rules

- English only in the repository (code, comments, commits, docs, tests).
- Never commit secrets, API keys, or `data/`.
- No outbound telemetry.
- Read `docs/adr/` before changing architecture.
- Domain logic lives in `pkg/`. The starter in `internal/app` and `cmd/llm-trainer` only wires
  stores, mounts, REST/MCP, and an optional panel.
- Spending actions (starting a Run) always require an explicit approve call. A run is created as
  `pending_approval` and moves to `queued` only after approval.
- Frontier-model answers (Claude, GPT/OpenAI API, Gemini, Grok) must never enter a dataset.
  Enforce this in import and keep the tests that prove it.

## Commands

```sh
go vet ./...
go test ./...
go build -o llm-trainer ./cmd/llm-trainer
LLMTRAINER_ENV=dev ./llm-trainer serve
python3 -m unittest discover -s worker/tests -v
```

## Layout

- `cmd/llm-trainer`: binary and embedded `dist/` (minimal console in milestone 1).
- `internal/app`: store open, module mount, seed, HTTP host, console commands.
- `pkg/schema`: Entity v3 model for the trainer collections.
- `pkg/trainer`: domain module (import, run approval, claim, report, promote, export, bundle, eval).
- `pkg/record`: JSONL record types (`conversation`, `feedback`, `sft`, `dpo`).
- `pkg/provenance`: allow-list and frontier-model filter.
- `pkg/judge`: eval judge interface, deterministic stub, GigaChat-4-708B client.
- `worker/`: Python training worker (HF TRL LoRA, GGUF Q8_0 export, CPU smoke recipe).
- `design/modules/trainer/`: module manifest and navigation vocabulary.
- `docs/adr/`: architecture decisions.
