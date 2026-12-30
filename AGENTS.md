# AGENTS.md

How agents work in this repository. Read this file before changing code.

LLM Trainer is a domain module plus starter binary on fastygo/server (Entity v3, REST, MCP, jobs)
and fastygo/core (admin panel, schema-driven resources). It is not a reimplementation of either.

Dependency direction: `fastygo/server` <- `fastygo/core` <- LLM Trainer (starter + `pkg/trainer`).

## Commands

```sh
go vet ./...
go test ./... -count=1
go build -o llm-trainer ./cmd/llm-trainer
bun install && bun run build:ui          # embeds the fastygo/core Svelte panel into cmd/llm-trainer/dist
bash scripts/check-core-pins.sh          # package.json git SHA vs go.mod 12-char pin
bash scripts/check-english.sh
bash scripts/smoke.sh                    # install, import, approve, stub worker
bash scripts/cpu-cycle.sh                # real SmolLM2-135M-Instruct SFT→DPO→eval→promote (needs worker/requirements-train.txt)
bash scripts/cpu-embedding.sh            # tiny BERT retrieval→embedding run→trainer-encoded eval (promote only if it beats base)→export→bundle
python3 -m unittest discover -s worker/tests -v
LLMTRAINER_ENV=dev LLMTRAINER_OFFLINE=1 ./llm-trainer serve
./llm-trainer validate testdata/sample.jsonl
./llm-trainer validate testdata/recipes/qwen3-1.7b.json
./llm-trainer actions
./llm-trainer action trainer.preview --input '{}'
```

Training console (sheet menu, side panel, approve-spend dialog): http://127.0.0.1:8080/ and `/console`.
The core panel at `/admin` is available when `LLMTRAINER_ENV=dev`. Production uses bearer tokens
(`LLMTRAINER_OWNER_TOKEN`, `LLMTRAINER_WORKER_TOKEN`, `LLMTRAINER_AGENT_TOKEN`); OfflinePrincipal
is only enabled in explicit dev mode. Approve and promote are owner-only (`schema.write`).

## Rules

- English only in developer-facing surfaces (code, comments, commits, docs, tests, API, MCP tool names/descriptions/errors, CLI). Russian is allowed only in UI locale JSON under `**/locales/*.json`. `scripts/check-english.sh` fails on Cyrillic outside those files.
- Never commit secrets, API keys, or `data/`.
- No outbound telemetry.
- Read `docs/adr/` (including ADR-0007 contract, ADR-0008 autonomous mode, ADR-0009 retrieval records, ADR-0010 base-model catalog, ADR-0011 Q8_0 serving) and `docs/slo.md` before changing architecture or adding a hot path.
- DRY, KISS, SOLID. Prefer a vertical slice over a shared kitchen-sink helper. OOP only where it fits Go (small interfaces, no struct hierarchies).
- TDD: tests first for new behavior. A failing test lands in the same change as the implementation.
- Domain logic lives in `pkg/`. The starter in `internal/app` and `cmd/llm-trainer` only wires stores, mounts, REST/MCP, and the panel.
- API-first: every feature lands in REST + MCP before UI. The UI calls the same actions.
- UI: mobile-first, mobile sheet (drawer) menu, system / dark / light, skins Sky / Minimal / Grafite. Reuse `@fastygo/core-tokens` from fastygo/core; do not fork the token package.

### Frontier-provenance (hard rule)

Frontier-model answers (Claude, GPT/OpenAI API, Gemini, Grok) must never enter a dataset.
Enforce this in import and keep the tests that prove it (`testdata/forbidden.jsonl`, `pkg/provenance`).
Allow-list: `gigachat-4-708b`, `godudy` / `godudy-rag`, `human`, `deepseek`, `mistral`, `gpt-oss`, `qwen`.

### Spend-approval (hard rule)

Spending actions (starting a Run) always require an explicit approve call. A run is created as
`pending_approval` with a cost/time estimate (planning figure, not a quote) and moves to `queued`
only after `trainer.runs.approve`. The worker claims `queued` runs under an exclusive lease.
Never auto-queue GPU work from create, import, or a UI shortcut. Approve, reject, and promote
are owner-only; an MCP agent may create a run and read a preview but cannot approve that run.
See `docs/adr/ADR-0004-owner-only-approval.md` and `docs/adr/ADR-0005-auth-model.md`.
A run requires an active eval suite. Stub judges, stub artifacts, and scoring of
reference answers never allow promote (`docs/adr/ADR-0006-eval-gates.md`).

Import accepts only records with consent purpose `llm_training` and anonymization status other than
`none`. `review.status` may be `pending`; versions include only `approved` items from accepted batches.
A run binds to an immutable dataset version (`docs/adr/ADR-0003-dataset-versioning.md`). Empty train split fails the run.

## Layout

- `cmd/llm-trainer`: binary and embedded `dist/` (core Svelte panel + `console.html`).
- `internal/app`: store open, module mount, seed, HTTP host, panel plugins, console commands.
- `pkg/schema`: Entity v3 model for the trainer collections.
- `pkg/trainer`: domain module, one file (or file pair + `_test.go`) per vertical slice.
- `contracts/llm-trainer/v1/`: published JSON Schema (Draft 2020-12) and SHA256SUMS.
- `pkg/record`: JSONL record types (`conversation`, `feedback`, `sft`, `dpo`, `retrieval`); validation loads the schema.
- `docs/contract-v1.md`, `docs/producer-guide.md`, `docs/versioning.md`, `docs/parity-matrix.md`, `docs/base-models.md`.
- `pkg/basemodel`: train_base / generator / judge / example_synth catalog, 8B cap, `ggufConvert`.
- `pkg/recipe`: LoRA/MNRL recipe schema validation and per-base presets (Q8_0 only).
- `docs/lora-recipes.md`, `docs/embedding-export.md`.
- `pkg/provenance`: allow-list and frontier-model filter.
- `pkg/judge`: eval judge interface, deterministic stub, GigaChat-4-708B client (fake OpenAI server in tests).
- `pkg/langfuse`: public API adapter (fake server in tests).
- `pkg/gpu`: rental provider interface (fake provider in tests).
- `pkg/apiclient`: thin REST client for CLI/MCP parity.
- `worker/`: Python training worker (HF TRL LoRA, sentence-transformers MNRL embeddings, GGUF Q8_0 export, CPU smoke recipe).
- `web/`: overlay and console sources copied into `dist/` by `bun run build:ui`.
- `design/modules/trainer/`: module manifest, entity mirror, navigation vocabulary.
- `docs/adr/`, `docs/slo.md`: architecture and service objectives.
- `.cursor/skills/`: add-a-slice, run-smoke, release-check.

## Vertical slices

Each new feature is its own slice: handler + schema fields + service + tests + UI screen
(schema-driven list/detail and/or console view). See `.cursor/skills/add-a-slice/SKILL.md`.
