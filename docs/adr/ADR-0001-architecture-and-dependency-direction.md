# ADR-0001: Architecture and dependency direction

Status: accepted
Date: 2026-12-30

## Context

LLM Trainer is a standalone full-cycle training product: datasets, SFT then DPO, eval suite,
promote, GGUF Q8_0 export, and a bundle (weights + datasets + eval suite + recipe + agent harness).
It must run in the owner's infrastructure and in a client's VPC. The owner decided to build it on
fastygo/server, fastygo/core and the adminity starter pattern, not as a new stack and not as a
copy of ui8kit/svelte-cms.

fastygo/server is the headless data core (Entity v3 `urn:smarty-cab:entity:3`, sqlite/postgres
drivers, REST, MCP JSON-RPC 2.0, jobs). fastygo/core is the domain-agnostic admin layer. Adminity
is the CRM starter that shows how a domain module (fastygo/crm) is wired on core.

## Decision

1. One Go module, `github.com/fastygo/llm-trainer`, builds one binary, `cmd/llm-trainer`.
2. The training domain is a `ports.Module` (`pkg/trainer`) plus an Entity v3 schema (`pkg/schema`).
   Collections are first-class Entity v3 resources, not Go structs re-stored by the starter.
3. Dependency direction:

   ```
   fastygo/server  <-  fastygo/core  <-  llm-trainer (starter + pkg/trainer)
   ```

   LLM Trainer never reimplements storage, REST, MCP, jobs, or the panel. It registers a module,
   mounts it on a dataset, and adds training-specific actions.
4. API + MCP from day one. The starter mounts fastygo/server's `httpapi` handler (`/api/v1` REST
   and `POST /mcp`). Every UI operation is a CoreService call that both transports already expose
   (CRUD via records, domain operations via `ExecuteAction` / module MCP tools).
5. The starter does **not** use Laravel Go. Adminity uses Laravel Go because it is an SSR admin
   host. LLM Trainer is API-first and must be easy to run in client infra; `net/http` plus
   `mount.Mount` / `httpapi.NewHandler` is the server-native host path. Console commands
   (`serve`, `install`, `import`) live on the binary, not on a framework command bus.
6. Spending: creating a Run never queues GPU work. The run is stored as `pending_approval` with a
   cost and time estimate. Only `trainer.runs.approve` moves it to `queued`. The worker claims
   `queued` runs. This applies equally to the UI, REST, MCP, and the CLI.
7. Provenance is fail-closed. Import rejects any assistant turn whose generator is a frontier
   model (Claude, OpenAI GPT APIs, Gemini, Grok) or is not on the allow-list
   (GigaChat-4-708B, GoDudY/RAG, human, DeepSeek, Mistral, gpt-oss, Qwen).
8. The Python worker is a separate process in `worker/`. It talks only to the public REST API.
   It does not import Go packages and does not write the store itself.
9. Layout mirrors adminity where it is useful: `cmd/`, `internal/app/`, `docs/adr/`,
   `design/modules/<module>/`, `scripts/`. Domain code is in `pkg/` like fastygo/crm, because
   this repository is both the module and the starter.

## Consequences

- Adding a collection means editing the Entity v3 schema and, when the write path is privileged
  (import, run lifecycle, promote, export), adding a module action with REST and MCP names.
- The Svelte panel from fastygo/core is optional for milestone 1. Schema-driven CRUD will appear
  once `bun run build:ui` embeds the core panel. Until then a minimal HTML console and the
  REST/MCP surface are the working UX.
- Pin fastygo/server and fastygo/core by commit, the same way adminity pins core.
