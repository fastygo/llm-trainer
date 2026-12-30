# fastygo/llm-trainer

Standalone full-cycle LLM training foundation: datasets → SFT → DPO → eval suite → promote → export GGUF Q8_0 → bundle (weights + datasets + eval suite + training recipe + agent harness).

Built as a **domain module + starter binary** on [fastygo/server](https://github.com/fastygo/server) (Entity v3, sqlite/postgres, REST, MCP JSON-RPC 2.0, jobs) and [fastygo/core](https://github.com/fastygo/core) (admin panel). The wiring follows [fastygo/adminity](https://github.com/fastygo/adminity). LLM Trainer does not reimplement storage, REST, MCP, or the panel. See [docs/adr/ADR-0001-architecture-and-dependency-direction.md](docs/adr/ADR-0001-architecture-and-dependency-direction.md).

It is meant to run in the owner's infrastructure and in a client's VPC. There is no outbound telemetry.

GoDudY (YSELF assistant/mascot) is the first owner model. The same pipeline trains commercial client models.

## Quick start

```sh
go build -o llm-trainer ./cmd/llm-trainer
LLMTRAINER_ENV=dev LLMTRAINER_OFFLINE=1 ./llm-trainer install
LLMTRAINER_ENV=dev LLMTRAINER_OFFLINE=1 ./llm-trainer serve
```

Open http://127.0.0.1:8080/ for the milestone-1 HTML console. REST is `/api/v1`, MCP is `POST /mcp`.

In another terminal:

```sh
# 1. Import the four JSONL record types (conversation, feedback, sft, dpo)
./llm-trainer import --file testdata/sample.jsonl --dataset godudy-ds-v0

# 2. Create a CPU smoke run. It is stored as pending_approval with a $0 estimate.
curl -sS -X POST http://127.0.0.1:8080/api/v1/datasets/trainer/actions/trainer.runs.create \
  -H 'Content-Type: application/json' \
  -d '{"type":"sft","datasetId":"godudy-ds-v0","recipe":{"preset":"smoke","stub":true}}'

# 3. Explicit approve is the only path from pending_approval to queued.
curl -sS -X POST http://127.0.0.1:8080/api/v1/datasets/trainer/actions/trainer.runs.approve \
  -H 'Content-Type: application/json' \
  -d '{"runId":"<id from create>"}'

# 4. Worker claims queued runs. Stub mode needs no GPU and no Hugging Face.
LLMTRAINER_STUB=1 PYTHONPATH=worker python3 -m llm_trainer_worker \
  --base-url http://127.0.0.1:8080 --dataset trainer --once
```

`scripts/smoke.sh` runs the same loop locally.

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

POST that body to `/mcp`. `tools/list` includes every trainer action the UI can call.

## Provenance (hard rule)

Every assistant turn must carry a generator on the allow-list:

`gigachat-4-708b`, `godudy-rag` / `godudy`, `human`, `deepseek`, `mistral`, `gpt-oss`, `qwen`.

Import **rejects** any record whose answer provenance is a frontier model (Claude, GPT/OpenAI APIs, Gemini, Grok), even if `training_allowed` is true. `testdata/forbidden.jsonl` is the fixture.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLMTRAINER_ENV` / `APP_ENV` | `production` | `dev` enables the optional core panel login |
| `LLMTRAINER_DATA` | `data` | Databases and artifacts |
| `LLMTRAINER_DSN` | `sqlite://<data>/trainer.db` | Core store (`sqlite://` or `postgres://`) |
| `LLMTRAINER_LISTEN` | `127.0.0.1:8080` | HTTP bind address |
| `LLMTRAINER_OFFLINE` | `1` | OfflinePrincipal for REST/MCP (single-user / client lab) |
| `LLMTRAINER_JUDGE` | `stub` | Set `gigachat` plus `CLOUDRU_API_KEY` to use GigaChat-4-708B |
| `CLOUDRU_API_KEY` | empty | Cloud.ru Foundation Models key (never committed) |
| `LLMTRAINER_STUB` | unset | Worker: skip HF/TRL and write a GGUF marker file |

## Commands

- `llm-trainer install` — create the data directory and the `trainer` dataset
- `llm-trainer serve` — REST + MCP + console
- `llm-trainer import --file <jsonl> --dataset <id>` — validated JSONL import
- `llm-trainer version`

## Tests

```sh
go vet ./...
go test ./...
python3 -m unittest discover -s worker/tests -v
```

## Layout

- `cmd/llm-trainer` — binary, embeds `dist/` (HTML console in milestone 1)
- `internal/app` — store, seed, mount, HTTP host
- `pkg/schema` — Entity v3 model
- `pkg/trainer` — domain module (import, run approval, claim, report, promote, export, bundle, eval)
- `pkg/record` / `pkg/provenance` — JSONL types and the fail-closed generator filter
- `pkg/judge` — eval judge interface, deterministic stub, GigaChat-4-708B client
- `worker/` — Python TRL worker
- `design/modules/trainer/` — manifest and Langfuse-like vocabulary
- `docs/adr/` — architecture decisions

## License

Apache-2.0
