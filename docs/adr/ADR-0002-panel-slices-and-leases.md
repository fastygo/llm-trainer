# ADR-0002: Core panel, vertical slices, and worker leases

Status: accepted
Date: 2026-12-30

## Context

Milestone 1 shipped REST, MCP, a domain module, and a placeholder HTML console. Milestone 2
needs the real fastygo/core Svelte panel, owner engineering rules (ADR, SLO, DRY/KISS/SOLID,
TDD, VSA, AGENTS.md, skills), and stronger run isolation so two workers cannot train the same job.

fastygo/core's panel is schema-driven (List / Form / Detail) with a mobile sheet menu, system /
light / dark theme, and skins Sky, Minimal, Grafite from `@fastygo/core-tokens`. Custom module
screens in `design/modules` are specs; they are not compiled into App.svelte. External plugins
render as JSON unless the host injects an overlay.

## Decision

1. Embed the pinned fastygo/core web app with `bun run build:ui` (adminity pattern: git
   dependency `@fastygo/core-workspace`, `scripts/link-core.ts`, copy into `cmd/llm-trainer/dist`).
   Do not fork `@fastygo/core-tokens`.
2. Keep a trainer console at `/` and `/console` for Training Preview: table + detail side panel +
   approve-spend dialog. The Svelte panel at `/admin` is the schema-driven Langfuse-like surface
   (Datasets, Dataset items, Experiments, Scores, Runs, Models, Export, Bundle). A small overlay
   enhances `/admin/p/preview` with the same approve-spend dialog.
3. New behavior is a vertical slice: action handler, schema fields, tests, and a UI screen. Files
   live next to the existing trainer package (`arena.go`, `lease.go`, `bundle.go`, `preview.go`)
   rather than a new nested module, because one `ports.Module` already owns the dataset.
4. Claims take an exclusive lease (`leaseToken`, `leaseUntil`, optimistic version). A second claim
   on the same queued run fails or retries onto another run. Report requires the holding worker
   id or lease token. An expired lease may be stolen.
5. `trainer.eval.arena` scores holdout_eval + unseen with the configured judge (stub or GigaChat).
   `trainer.models.promote` refuses unless the latest arena for that model passes the threshold.
6. `trainer.bundles.create` writes a real zip (weights if present, datasets JSONL, eval suite,
   recipe, agent harness). GGUF Q8_0 is produced by the worker when llama.cpp is on `LLAMA_CPP_DIR`;
   otherwise a marker file is packaged and noted in MANIFEST.json.
7. Real tiny-random Qwen2 TRL LoRA is a documented local target plus `workflow_dispatch` CI job.
   Default PR CI stays on the stub trainer so it stays green without Hugging Face.

## Consequences

- `cmd/llm-trainer/dist` is a build artifact of the pinned core commit; keep the pin in
  `package.json` and `go.mod` identical (`scripts/check-core-pins.sh`).
- Adding a collection still means Entity v3 + module action + REST/MCP names, then UI.
- Overlay JS is host-owned because core Plugin.svelte dumps JSON for unknown plugins.
