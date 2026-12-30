# ADR-0004: Owner-only approval and promote

Status: accepted
Date: 2026-12-30

## Context

Spend approval is a hard rule: creating a run never queues work. Milestone 2 let any principal
with `records.write` call `trainer.runs.approve` and `trainer.models.promote`. An MCP agent that
can create a run could therefore approve its own spend. The owner asked for a separate owner-only
capability so an agent can create a run and read a preview but cannot approve it.

fastygo/server maps roles to a fixed capability set. `RoleAdmin` includes `schema.write`;
`RoleWrite` and `DefaultAgentPrincipal` do not. Server does not let a module extend `roleCaps`
without a fork.

## Decision

1. `trainer.CapApprove` is `schema.write`. Actions `runs.approve`, `runs.reject`, and
   `models.promote` require it. Create, preview, claim, report, import, and cancel stay on
   `records.write` / `records.read`.
2. Production tokens:
   - Owner: `RoleAdmin`, `MCPAccess: true` (REST and MCP may approve).
   - Worker: `RoleWrite`, no MCP full access (claim and report only).
   - Agent: `RoleWrite`, MCP restricted to `DefaultAgentPrincipal` (create + preview, no approve).
3. `OfflinePrincipal` still has every capability so local labs and existing tests keep working
   when `LLMTRAINER_ENV=dev` and `LLMTRAINER_OFFLINE=1`.
4. MCP `tools/list` advertises approve/promote with `RequiredCap` equal to `CapApprove`. The
   transport remains; the principal decides whether the call succeeds.

## Consequences

- An MCP agent with the agent token can create a run and call `trainer.preview` and will receive
  `forbidden` on `trainer.runs.approve` of that run.
- Owner approval remains a same-request state transition (`pending_approval` → `queued`).
- Promote stays blocked on a passing arena in addition to the owner capability.
