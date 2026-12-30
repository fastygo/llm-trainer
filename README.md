# fastygo/llm-trainer

Standalone full-cycle LLM training foundation: datasets → SFT → DPO → eval suite → promote → export GGUF Q8_0 → bundle (weights + datasets + eval suite + training recipe + agent harness).

Built as a **domain module + starter binary** on [fastygo/server](https://github.com/fastygo/server) (Entity v3, sqlite/postgres, REST, MCP JSON-RPC 2.0, jobs) and [fastygo/core](https://github.com/fastygo/core) (admin panel). The wiring follows [fastygo/adminity](https://github.com/fastygo/adminity). LLM Trainer does not reimplement storage, REST, MCP, or the panel. See [docs/adr/ADR-0001-architecture-and-dependency-direction.md](docs/adr/ADR-0001-architecture-and-dependency-direction.md), [ADR-0002](docs/adr/ADR-0002-panel-slices-and-leases.md), [ADR-0003](docs/adr/ADR-0003-dataset-versioning.md), [ADR-0004](docs/adr/ADR-0004-owner-only-approval.md), [ADR-0005](docs/adr/ADR-0005-auth-model.md), [ADR-0006](docs/adr/ADR-0006-eval-gates.md), and [ADR-0010](docs/adr/ADR-0010-base-model-catalog-and-roles.md).

It is meant to run in the owner's infrastructure and in a client's VPC. There is no outbound telemetry.

GoDudY (YSELF assistant/mascot) is the first owner model. The same pipeline trains commercial client models.

Agents: read [AGENTS.md](AGENTS.md), [docs/slo.md](docs/slo.md), and `.cursor/skills/`.

## Quick start

```sh
go build -o llm-trainer ./cmd/llm-trainer
LLMTRAINER_ENV=dev LLMTRAINER_OFFLINE=1 ./llm-trainer install
LLMTRAINER_ENV=dev LLMTRAINER_OFFLINE=1 ./llm-trainer serve
```

- Training console (mobile sheet menu, table + detail side panel, approve-spend dialog): http://127.0.0.1:8080/ and `/console`
- Core Svelte panel (Langfuse-like resources, skins Sky / Minimal / Grafite, system/light/dark): http://127.0.0.1:8080/admin
- REST `/api/v1`, MCP `POST /mcp` (in production, send `Authorization: Bearer <token>`)

Rebuild the embedded panel after changing `web/` or bumping the core pin:

```sh
bun install && bun run build:ui
```

In another terminal:

```sh
# 1. Import the four JSONL record types (conversation, feedback, sft, dpo)
./llm-trainer import --file testdata/sample.jsonl --dataset godudy-ds-v0

# 2. Create a CPU smoke run. It is stored as pending_approval with a $0 estimate.
curl -sS -X POST http://127.0.0.1:8080/api/v1/datasets/trainer/actions/trainer.runs.create \
  -H 'Content-Type: application/json' \
  -d '{"type":"sft","datasetId":"godudy-ds-v0","recipe":{"preset":"smoke","stub":true}}'

# 3. Preview pending spend (same payload the approve dialog uses).
curl -sS -X POST http://127.0.0.1:8080/api/v1/datasets/trainer/actions/trainer.preview \
  -H 'Content-Type: application/json' -d '{}'

# 4. Explicit approve is the only path from pending_approval to queued.
curl -sS -X POST http://127.0.0.1:8080/api/v1/datasets/trainer/actions/trainer.runs.approve \
  -H 'Content-Type: application/json' \
  -d '{"runId":"<id from create>"}'

# 5. Worker claims queued runs under an exclusive lease. Stub mode needs no GPU and no Hugging Face.
LLMTRAINER_STUB=1 PYTHONPATH=worker python3 -m llm_trainer_worker \
  --base-url http://127.0.0.1:8080 --dataset trainer --once
```

`scripts/smoke.sh` runs the same loop locally. Real SmolLM2-135M-Instruct TRL LoRA: [docs/cpu-smoke.md](docs/cpu-smoke.md).

### MCP

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "tools/call",
  "params": {
    "name": "trainer.runs.approve",
    "arguments": {
      "datasetId": "trainer",
      "input": { "runId": "<id>" }
    }
  }
}
```

POST that body to `/mcp`. `tools/list` includes every trainer action the UI can call, including `trainer.eval.arena` and `trainer.preview`.

## Provenance (hard rule)

Every assistant turn must carry a generator on the allow-list:

`gigachat-4-708b`, `godudy-rag` / `godudy`, `human`, `deepseek`, `mistral`, `gpt-oss`, `qwen`, `gemma`, `muse-glimmer`.

Import **rejects** any record whose answer provenance is a frontier model (Claude, GPT/OpenAI APIs, Gemini, Grok), even if `training_allowed` is true. `testdata/forbidden.jsonl` is the fixture.

Base models: [docs/base-models.md](docs/base-models.md). Fine-tunes stay at or under 8B total parameters (`train_base`). Medium models (Nemo 12B, Gemma 4 12B/26B-A4B/31B, Mistral Large 3) are generator/judge/example_synth only. `trainer.models.bases` is the catalog (`ggufConvert` flags llama.cpp Q8_0 support). LoRA recipes: [docs/lora-recipes.md](docs/lora-recipes.md). Embeddings export GGUF Q8_0 as the primary artifact (ONNX secondary).

## Spend approval (hard rule)

Creating a run never queues work. The run is `pending_approval` with a cost/time estimate (planning figure, not a quote). Only `trainer.runs.approve` (owner-only) moves it to `queued`. An MCP agent can create a run and call `trainer.preview` but cannot approve its own run. Workers take an exclusive lease on claim and send `LLMTRAINER_WORKER_TOKEN` outside the lab.

Import requires consent purpose `llm_training` and anonymization other than `none`. `review.status` may be `pending` on ingest; dataset versions include only `approved` items from **accepted** batches (legacy approved lines with no `batchId` still version). Record ids are unique within a dataset. A run binds to that version. Only the train split is trained; an empty train set fails. Batch sampling review: [docs/review-batches.md](docs/review-batches.md).

## Eval arena

`trainer.eval.arena` scores `holdout_eval` and `unseen` cases with the configured judge (stub or GigaChat). Generation fine-tunes register a versioned adapter (`trainer.adapters.eval` / `compare` / `merge` / `continue`). Eval is base Q8_0 + LoRA; owner-only merge produces the serving GGUF. `trainer.models.promote` refuses until the model is merged Q8_0 and the latest arena passes the threshold (default 0.7). See [docs/adapters.md](docs/adapters.md). Bounded r×LR sweeps (`trainer.sweeps.create` / `approve` / `compare`) stay pending until owner approval; see [docs/sweeps.md](docs/sweeps.md).

## Bundle

`trainer.bundles.create` writes a zip: `MANIFEST.json`, `recipe.json`, `indexing_recipe.json` (embeddings: `artifactSha256` + `quant`), `harness.json`, dataset JSONL, eval suite, and streamed weights. Missing weights fail the bundle. Real GGUF Q8_0 conversion needs `LLAMA_CPP_DIR` (`convert_hf_to_gguf.py` + `llama-quantize` in the root, `build/bin`, or `bin`); otherwise export fails closed instead of labelling F16 as Q8_0. CI installs llama.cpp.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLMTRAINER_ENV` / `APP_ENV` | `production` | `dev` enables the core panel and (with OFFLINE) lab auth |
| `LLMTRAINER_DATA` | `data` | Databases and artifacts |
| `LLMTRAINER_DSN` | `sqlite://<data>/trainer.db` | Core store (`sqlite://` or `postgres://`) |
| `LLMTRAINER_LISTEN` | `127.0.0.1:8080` | HTTP bind address |
| `LLMTRAINER_OFFLINE` | `1` in **dev only** | OfflinePrincipal for REST/MCP. Ignored in production. |
| `LLMTRAINER_OWNER_TOKEN` | empty | Required to `serve` in production. RoleAdmin, MCP full access. |
| `LLMTRAINER_WORKER_TOKEN` | empty | Worker bearer token (RoleWrite). |
| `LLMTRAINER_AGENT_TOKEN` | empty | MCP agent token (RoleWrite, cannot approve/promote). |
| `LLMTRAINER_JUDGE` | `stub` | Set `gigachat` plus `CLOUDRU_API_KEY` to use GigaChat-4-708B |
| `CLOUDRU_API_KEY` | empty | Cloud.ru Foundation Models key (never committed) |
| `CLOUDRU_BASE_URL` | Cloud.ru v1 | OpenAI-compatible Foundation Models URL |
| `CLOUDRU_MODEL` | `GigaChat/GigaChat-4-708B-A41` | Cloud.ru model id — **to be verified** against the catalog |
| `LANGFUSE_HOST` | empty | Self-hosted Langfuse origin, e.g. `https://langfuse.example.internal` (never Langfuse Cloud) |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` | empty | Langfuse Basic auth |
| `LLMTRAINER_STUB` | unset | Worker: skip HF/TRL and write a GGUF marker file |
| `LLAMA_CPP_DIR` | empty | Worker: real GGUF Q8_0 conversion (fails closed if llama-quantize is missing) |

## Commands

- `llm-trainer install` — create the data directory and the `trainer` dataset
- `llm-trainer serve` — REST + MCP + console + panel
- `llm-trainer import --file <jsonl> --dataset <id>` — validated JSONL import
- `llm-trainer actions` / `llm-trainer action <mcp-name> --input '{}'` — CLI parity with MCP
- `llm-trainer version`

Client VPC: [docs/deploy-client.md](docs/deploy-client.md).

## Tests

```sh
go vet ./...
go test ./...
python3 -m unittest discover -s worker/tests -v
bash scripts/check-english.sh
bash scripts/check-core-pins.sh
```

## Layout

- `cmd/llm-trainer` — binary, embeds `dist/` (fastygo/core Svelte panel + console)
- `internal/app` — store, seed, mount, HTTP host, panel plugins
- `pkg/schema` — Entity v3 model
- `pkg/trainer` — domain module (one file pair per slice: import, runs/lease, arena, bundle, preview, bases)
- `pkg/basemodel` — candidate base catalog, roles, 8B cap, denylist
- `pkg/record` / `pkg/provenance` — JSONL types and the fail-closed generator filter
- `pkg/judge` — eval judge, stub, GigaChat-4-708B (five axes, RAG, calibration)
- `pkg/langfuse` / `pkg/gpu` / `pkg/apiclient` — Langfuse adapter, GPU rental interface, CLI REST client
- `worker/` — Python TRL worker
- `web/` — console and panel overlay sources
- `design/modules/trainer/` — manifest and Langfuse-like vocabulary
- `docs/adr/`, `docs/slo.md` — architecture and service objectives
- `.cursor/skills/` — add-a-slice, run-smoke, release-check

## License

Apache-2.0
