# Client deployment

Run LLM Trainer in the owner's lab or a client VPC. Fill these values at
runtime. Never commit them. The process talks to REST `/api/v1` and MCP `POST /mcp`.

## Image

```sh
docker build -t llm-trainer:local .
docker run --rm -p 8080:8080 --env-file .env.client llm-trainer:local serve
```

`.env.client` is local only. `llm-trainer install` then `import` can run in a
one-shot container with the same env and a volume on `LLMTRAINER_DATA`.

## Keys and URLs the owner must fill

| Variable | Required to start | Used for |
| --- | --- | --- |
| `LLMTRAINER_ENV` | yes (`production`) | Fail-closed auth |
| `LLMTRAINER_OWNER_TOKEN` | **yes in production** | Owner REST/MCP (approve, promote, human labels) |
| `LLMTRAINER_WORKER_TOKEN` | yes when a worker runs | Worker claim/report |
| `LLMTRAINER_AGENT_TOKEN` | optional | MCP agent (create + preview, cannot approve) |
| `LLMTRAINER_DSN` | optional | `sqlite:///app/data/trainer.db` or `postgres://...` |
| `LLMTRAINER_LISTEN` | optional | Bind address (image default `0.0.0.0:8080`) |
| `LLMTRAINER_DATA` | optional | Data and artifacts |
| `LLMTRAINER_JUDGE` | optional | `gigachat` to enable the Cloud.ru judge |
| `CLOUDRU_API_KEY` | for GigaChat | Foundation Models key (never logged) |
| `CLOUDRU_BASE_URL` | optional | Default `https://foundation-models.api.cloud.ru/v1` |
| `CLOUDRU_MODEL` | optional | Default `GigaChat/GigaChat-4-708B-A41` — **to be verified** against the Cloud.ru catalog |
| `LANGFUSE_HOST` | for Langfuse import | Self-hosted origin, e.g. `https://langfuse.example.internal` |
| `LANGFUSE_PUBLIC_KEY` | with host | Basic auth user |
| `LANGFUSE_SECRET_KEY` | with host | Basic auth password |
| `LLAMA_CPP_DIR` | for GGUF Q8_0 | llama.cpp root (`llama-quantize` in root, `build/bin`, or `bin`) |
| `LLMTRAINER_BASE` | CLI | API URL for `llm-trainer action` |

Langfuse is **self-hosted OSS in Russia** (telemetry off). `LANGFUSE_HOST` must
point at that instance. No traces, datasets, or scores may be sent to Langfuse
Cloud.

GPU rental is a provider interface. Spend still requires `trainer.runs.approve`
then `trainer.gpu.start` (owner token + worker token). No cloud GPU is called
until those keys and a real provider are wired; tests use a fake provider.

## CLI (parity with MCP)

```sh
llm-trainer actions
llm-trainer action trainer.preview --base-url http://127.0.0.1:8080 --input '{}'
llm-trainer action trainer.runs.create --input '{"type":"sft","datasetId":"godudy-ds-v0","recipe":{"preset":"smoke"}}'
```

Every name from `llm-trainer actions` is a REST `/actions/<name>` call and an MCP tool.
