# ADR-0005: Authentication model

Status: accepted
Date: 2026-12-30

## Context

Main at 533752f defaulted `LLMTRAINER_OFFLINE` to `1`, so REST and MCP used `OfflinePrincipal`
(every capability) in production as well as in the lab. The README documented the core panel
dev login. Workers called the API with no bearer token. The review required: offline only in
explicit dev mode, a worker token, and no advertised panel login.

## Decision

1. `Offline()` is true only when `DevMode()` is on (`LLMTRAINER_ENV` / `APP_ENV` is `dev`,
   `development`, or `local`) **and** `LLMTRAINER_OFFLINE` is not `0`/`false`/`no`. Default
   environment is production; production never enables OfflinePrincipal, even if
   `LLMTRAINER_OFFLINE=1`.
2. Production `serve` requires `LLMTRAINER_OWNER_TOKEN`. Without it the process refuses to
   listen. Optional `LLMTRAINER_WORKER_TOKEN` and `LLMTRAINER_AGENT_TOKEN` compile into
   `httpapi.Credential` grants (see ADR-0004).
3. The Python worker sends `Authorization: Bearer` from `--token` or `LLMTRAINER_WORKER_TOKEN`.
   In the local lab (dev + offline) the header may be omitted because OfflinePrincipal is used.
4. CLI `install` / `import` still execute in-process with `OfflinePrincipal` because they have
   filesystem access to the data directory. HTTP is the boundary that is fail-closed.
5. The core panel `Dev: DevMode()` login remains a fastygo/core feature of `LLMTRAINER_ENV=dev`
   only. It is not documented in the README as a way to run the product.

## Consequences

- CI and `scripts/smoke.sh` keep `LLMTRAINER_ENV=dev` and `LLMTRAINER_OFFLINE=1` so
  unauthenticated curl continues to work in the lab.
- A client VPC deployment fills in tokens (and later Langfuse / GigaChat / GPU keys) and talks
  to REST and MCP with those tokens.
- Missing credentials fail closed (401 / no principal), never as a silent admin.
